def iomt_blue_reward(rewarder, **kwargs):
    """
    Healthcare-aware reward function for IoMT network defense.
    Balanced to ensure the Blue Agent can learn meaningful strategies:
    - Availability rewards for keeping medical devices operational
    - Scaled penalties for Red Agent progression (not per-step)
    - Action costs proportional to impact
    - Decoy hit bonuses
    """
    blue_agent_result = kwargs.get("blue_agent_result", None)
    red_agent_result  = kwargs.get("red_agent_result", None)

    b = 0
    b_recurring = 0

    # --- Red Agent outcome ---
    if red_agent_result.success and red_agent_result.target_host != "invalid":
        if red_agent_result.target_host.decoy:
            # Red hit a decoy - big reward for Blue
            b += 200
        else:
            # Red succeeded on a real host - phase-scaled penalty
            target_name = red_agent_result.target_host.name
            action_name = red_agent_result.action.get_name()

            phase_penalty = {
                "ARTPingSweep":           -1,
                "ARTPortScan":            -2,
                "ARTDiscovery":           -5,
                "ARTLateralMovement":     -10,
                "ARTPrivilegeEscalation": -20,
                "ARTImpact":              -50,
            }.get(action_name, -5)

            # Multiply by host criticality
            if "patient" in target_name or "infusion" in target_name or "ventilator" in target_name:
                phase_penalty *= 3
            elif "ehr" in target_name or "pacs" in target_name or "pharmacy" in target_name:
                phase_penalty *= 2
            elif "mqtt" in target_name:
                phase_penalty *= 2.5
            elif "auth" in target_name:
                phase_penalty *= 2

            b += phase_penalty

    elif not red_agent_result.success:
        # Red failed - small reward for Blue
        b += 2

    # --- Blue Agent action costs ---
    if blue_agent_result.name == "isolate":
        if blue_agent_result.success and blue_agent_result.target:
            target = blue_agent_result.target
            if "patient" in target or "infusion" in target or "ventilator" in target:
                b -= 20
                b_recurring = -5
            elif "mqtt" in target:
                b -= 15
                b_recurring = -3
            elif "ehr" in target or "pacs" in target or "pharmacy" in target:
                b -= 10
                b_recurring = -2
            else:
                b -= 3
                b_recurring = -1
        elif not blue_agent_result.success:
            b -= 1

    elif blue_agent_result.name == "restore":
        if blue_agent_result.success:
            b += 3

    elif blue_agent_result.name == "deploy_decoy":
        if blue_agent_result.id == "decoy_limit_exceeded":
            b -= 100
        elif blue_agent_result.success:
            b -= 1

    elif blue_agent_result.name == "remove_decoy":
        b -= 1

    # --- Availability reward ---
    medical_devices = ["patient_monitor_0", "patient_monitor_1",
                       "infusion_pump_0", "infusion_pump_1", "ventilator_0"]
    operational_count = 0
    for dev_name in medical_devices:
        if dev_name in rewarder.network.hosts:
            host = rewarder.network.hosts[dev_name]
            if not host.isolated:
                operational_count += 1

    # +5 per operational device per step
    b += operational_count * 5

    return b, b_recurring
