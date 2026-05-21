from typing import Dict
from cyberwheel.blue_actions.blue_action import SubnetAction, generate_id, BlueActionReturn
from cyberwheel.network.network_base import Network
from cyberwheel.network.subnet import Subnet


class IsolateHost(SubnetAction):
    """
    Isolates the most recently attacked host on a given subnet.
    Effective at stopping attacks but costly for network availability,
    especially on medical device subnets.
    """
    def __init__(self, network: Network, configs: Dict[str, any], **kwargs) -> None:
        super().__init__(network, configs)
        self.isolated_hosts = []

    def execute(self, subnet: Subnet, **kwargs) -> BlueActionReturn:
        # Find hosts on this subnet that are not already isolated
        hosts_on_subnet = self.network.get_all_hosts_on_subnet(subnet)
        target_host = None
        for host in hosts_on_subnet:
            if not host.isolated and not host.decoy:
                target_host = host
                break

        if target_host is None:
            return BlueActionReturn("", False, 0, target=subnet.name)

        self.network.isolate_host(target_host, subnet)
        self.isolated_hosts.append((target_host, subnet))
        return BlueActionReturn(
            generate_id(), True, 0, target=target_host.name
        )
