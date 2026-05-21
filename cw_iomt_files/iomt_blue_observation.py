import numpy as np
from typing import Iterable

from cyberwheel.detectors.alert import Alert
from cyberwheel.observation.blue_observation import BlueObservation
from cyberwheel.network.network_base import Network
from cyberwheel.detectors.handler import DetectorHandler


class IoMTBlueObservation(BlueObservation):
    """
    Extended observation for IoMT multi-agent detection integration.

    Adds 2 detection signals to the standard Blue observation:
    - detected category (0-5: Benign, DDoS, DoS, MITM, MQTT, Recon)
    - confidence score (scaled to int 0-100)
    """

    def __init__(self, args, network, detector: DetectorHandler) -> None:
        super().__init__(args, network, detector)
        # Extend max_size by 2 for the detection signals
        self.detection_size = 2
        self.max_size = (2 * self.args.max_num_hosts) + len(self.attributes["standalone"]) + self.detection_size
        self._init_vars()

    def _init_vars(self):
        self.mapping = {host: i for i, host in enumerate(sorted(list(self.network.hosts.keys())))}
        self.len_alerts = len(self.mapping) * 2
        self.obs_vec = np.full(self.max_size, -1, dtype=np.int32)
        for i in range(self.len_alerts):
            self.obs_vec[i] = 0

    def create_obs_vector(self, alerts: Iterable[Alert], **kwargs) -> Iterable:
        barrier = self.len_alerts // 2

        # Refresh the non-history portion of the obs_vec
        for i in range(barrier):
            self.obs_vec[i] = 0

        # Trip alerts in observation space
        for alert in alerts:
            alerted_host = alert.src_host
            if not alerted_host or alerted_host.name not in self.mapping:
                continue
            index = self.mapping[alerted_host.name]
            self.obs_vec[index] = 1
            self.obs_vec[index + barrier] = 1

        # Add standalone observation attributes
        standalone_start = self.len_alerts
        i = len(self.attributes["standalone"])
        for attr in self.attributes["standalone"]:
            obs_value = attr.get_obs_value(kwargs, default=-1)
            self.obs_vec[standalone_start + len(self.attributes["standalone"]) - i] = obs_value
            i -= 1

        # Add detection signals from IoMT detector
        detection = kwargs.get("detection", None)
        det_start = self.max_size - self.detection_size
        if detection:
            self.obs_vec[det_start]     = int(detection.get("category", 0))
            self.obs_vec[det_start + 1] = int(detection.get("confidence", 0.0) * 100)
        else:
            self.obs_vec[det_start]     = 0
            self.obs_vec[det_start + 1] = 0

        return self.obs_vec

    def reset(self, network) -> Iterable:
        self.network = network
        self._init_vars()
        self.detector.reset()
        return self.obs_vec
