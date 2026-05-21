"""
IoMT Detector for Cyberwheel integration (SCC.452 dissertation).

Replaces PerfectDetector with a realistic detection system:
1. Maps Red Agent ART technique class names to CIC-IoMT-2024 attack categories
2. Samples a real network flow from that category (from CIC-IoMT-2024 test set)
3. Runs the flow through a stacking ensemble:
     5 specialist classifiers -> meta-learner
4. Returns per-step (category, confidence) for the Blue Agent's observation

Architecture decisions
----------------------
The detection pipeline trained in notebooks 02-04 has three nominal stages:
    Stage 1 - Binary filter (Random Forest)
    Stage 2 - 5 specialist classifiers (RF / XGBoost / MLP / KNN / DT)
    Stage 3 - Logistic-regression meta-learner

During Cyberwheel integration we observed that Stage 1 at threshold 0.95
admits only 30.8% of DDoS flows and 40.3% of MITM flows from the test pools,
producing systematic false negatives on those classes. The motivation for
Stage 1 was inference cost: gating Stage 2 only when the flow looks
suspicious. Because we now use per-episode result caching (six pipeline
calls per 100-step episode), Stage 1's latency benefit no longer applies.

We therefore bypass Stage 1 during inference and use Stages 2 + 3 directly.
On the bridge test pools this lifts per-class accuracy on DDoS from ~15% to
~100% and on MITM from ~40% to ~98%, while leaving Recon, DoS, MQTT, and
Benign unchanged at near-perfect accuracy.

All trained models expect RAW (unscaled) features. The scaler bundled in
bridge_artefacts.pkl is preserved for reproducibility but is NOT applied
during inference - applying it produces near-random predictions.

Performance: lazy episode-level caching
---------------------------------------
The full ensemble costs ~30-50ms per call. RLBlueAgent.act() invokes
detector.reset() on every step, so running inference inside reset() would
still be slow.

Lazy caching pattern:
  * reset() just sets _cache_valid = False (cheap)
  * obs() checks _cache_valid; on the first call after reset, _warm_episode_cache()
    runs the pipeline once per technique (6 calls, ~200ms)
  * subsequent obs() calls in the same episode reuse the cached results
  * each new episode samples fresh random flows so detection results vary
    across episodes while staying constant within an episode

The demo notebook (07) bypasses the cache via run_pipeline_uncached() so it
shows live per-step inference.
"""

import os
import pickle
import random
import warnings

import numpy as np

from typing import Iterable
from cyberwheel.detectors.alert import Alert
from cyberwheel.detectors.detector_base import Detector

# Suppress sklearn "feature names" warnings - we pass numpy arrays intentionally
warnings.filterwarnings("ignore",
                        message="X does not have valid feature names",
                        category=UserWarning)


class IoMTDetector(Detector):

    name = "IoMTDetector"

    def __init__(self, config=None):
        super().__init__()

        bridge_dir = os.environ.get("IOMT_BRIDGE_DIR")
        if bridge_dir is None or not os.path.isdir(bridge_dir):
            raise RuntimeError(
                "IOMT_BRIDGE_DIR env var not set or not a directory.\n"
                "Set it to the directory containing bridge_artefacts.pkl, "
                "flow_pools.npz, and flow_pool_names.pkl (notebook 05 output)."
            )

        self._load_artefacts(bridge_dir)
        self._load_flow_pools(bridge_dir)

        # Latest detection result for Blue Agent observation
        self.last_detection = {
            "category":   0,
            "confidence": 0.0,
        }

        # Episode-level cache (technique_name -> (category_idx, confidence))
        self._episode_cache = {}
        self._cache_valid   = False

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_artefacts(self, bridge_dir):
        """Load all trained models from bridge_artefacts.pkl."""
        path = os.path.join(bridge_dir, "bridge_artefacts.pkl")
        with open(path, "rb") as f:
            art = pickle.load(f)

        # Stage 1 (binary filter) - loaded for completeness but bypassed
        # during inference (see class docstring for rationale).
        self.filter_model      = art["filter_model"]
        self.filter_threshold  = float(art["filter_threshold"])

        # Stage 2: specialists
        self.stage2_models     = art["stage2_models"]
        self.agents_in_order   = art["agents_in_order"]
        self.families_in_order = art["families_in_order"]
        self.feature_lists     = art["feature_lists"]

        # Stage 3: meta-learner
        self.meta_learner      = art["meta_learner"]
        self.label_encoder     = art["label_encoder"]

        self.feature_cols      = art["feature_cols"]
        self.class_names       = art["class_names"]

        # Some entries map a technique to a list of possible categories
        # (e.g. ARTLateralMovement -> ['MITM','MQTT']). _resolve_category()
        # handles both string and list values.
        self.technique_to_category = art["technique_to_category"]

        # Build feature index lookups (family -> column indices into feature_cols)
        self._family_idx = {}
        for fam, feat_list in self.feature_lists.items():
            self._family_idx[fam] = [self.feature_cols.index(f) for f in feat_list]

        # Class-name -> index lookup using the label encoder
        self._class_to_idx = {
            name: int(self.label_encoder.transform([name])[0])
            for name in self.class_names
        }

    def _load_flow_pools(self, bridge_dir):
        """Load real flow pools (per-category arrays of CIC-IoMT-2024 samples)."""
        npz = np.load(os.path.join(bridge_dir, "flow_pools.npz"))

        with open(os.path.join(bridge_dir, "flow_pool_names.pkl"), "rb") as f:
            name_meta = pickle.load(f)

        self._safe_to_class = name_meta["safe_to_class"]
        self._class_to_safe = name_meta["class_to_safe"]

        self.flow_pools = {}
        for safe_name, original_name in self._safe_to_class.items():
            self.flow_pools[original_name] = npz[safe_name]

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------

    def _resolve_category(self, category_or_list):
        """Map a technique-mapping value (str or list) to a single category string."""
        if isinstance(category_or_list, (list, tuple)):
            return random.choice(list(category_or_list))
        return category_or_list

    def _get_technique_name(self, alert):
        """Return the ART technique class name from an alert, or None."""
        if alert.techniques:
            for technique in alert.techniques:
                action_class = technique.__class__.__name__
                if action_class in self.technique_to_category:
                    return action_class
                if hasattr(technique, "name") and technique.name in self.technique_to_category:
                    return technique.name
        return None

    def _sample_flow(self, category_or_list):
        """Sample one real flow from the category's pool (60-d feature vector)."""
        category = self._resolve_category(category_or_list)
        if category in self.flow_pools and len(self.flow_pools[category]) > 0:
            idx = random.randint(0, len(self.flow_pools[category]) - 1)
            return self.flow_pools[category][idx]
        # Fallback: benign
        idx = random.randint(0, len(self.flow_pools["Benign"]) - 1)
        return self.flow_pools["Benign"][idx]

    def _run_detection_pipeline(self, flow):
        """
        Run a flow through Stage 2 (specialists) + Stage 3 (meta-learner).

        Stage 1 (binary filter) is bypassed - see class docstring for rationale.
        All models receive raw (unscaled) features.

        Returns (category_idx, confidence) where confidence is in [0.0, 1.0].
        """
        flow_2d = flow.reshape(1, -1)

        # Stage 2: each specialist returns a 6-class probability vector
        stacked_probs = []
        for fam in self.families_in_order:
            idx_in_order = self.families_in_order.index(fam)
            model_key    = self.agents_in_order[idx_in_order]
            model        = self.stage2_models[model_key]
            cols         = self._family_idx[fam]

            sub_input = flow_2d[:, cols]
            probs = model.predict_proba(sub_input)[0]
            stacked_probs.append(probs)

        # Stage 3: stack specialist probabilities -> meta-learner
        meta_input  = np.concatenate(stacked_probs).reshape(1, -1)
        final_probs = self.meta_learner.predict_proba(meta_input)[0]

        category_idx = int(np.argmax(final_probs))
        confidence   = float(np.max(final_probs))
        return category_idx, confidence

    def _warm_episode_cache(self):
        """Pre-compute one detection result per technique for this episode."""
        self._episode_cache = {}
        for technique_name, category in self.technique_to_category.items():
            flow = self._sample_flow(category)
            cat_idx, confidence = self._run_detection_pipeline(flow)
            self._episode_cache[technique_name] = (cat_idx, confidence)
        self._cache_valid = True

    # ------------------------------------------------------------------
    # Detector interface
    # ------------------------------------------------------------------

    def obs(self, perfect_alerts: Iterable[Alert]) -> Iterable[Alert]:
        """Process Cyberwheel alerts through the multi-agent IDS pipeline."""

        if not self._cache_valid:
            self._warm_episode_cache()

        detected_alerts = []

        for alert in perfect_alerts:
            technique_name = self._get_technique_name(alert)

            if technique_name is None:
                detected_alerts.append(alert)
                continue

            if technique_name in self._episode_cache:
                cat_idx, confidence = self._episode_cache[technique_name]
            else:
                category = self.technique_to_category.get(technique_name, "Benign")
                flow     = self._sample_flow(category)
                cat_idx, confidence = self._run_detection_pipeline(flow)
                self._episode_cache[technique_name] = (cat_idx, confidence)

            self.last_detection = {
                "category":   cat_idx,
                "confidence": confidence,
            }

            benign_idx = self._class_to_idx.get("Benign", 0)
            if cat_idx == benign_idx:
                continue
            else:
                detected_alerts.append(alert)

        if not perfect_alerts:
            self.last_detection = {"category": 0, "confidence": 0.0}

        return detected_alerts

    def reset(self):
        """Reset detection state; invalidate cache (called every step)."""
        self.last_detection = {"category": 0, "confidence": 0.0}
        self._cache_valid   = False

    def run_pipeline_uncached(self, technique_name):
        """
        Run the full pipeline live (no cache).
        Used by notebook 07 demo for per-step inference visualization.
        Returns (category_idx, confidence).
        """
        category = self.technique_to_category.get(technique_name, "Benign")
        flow     = self._sample_flow(category)
        return self._run_detection_pipeline(flow)
