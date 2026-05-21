from typing import Dict
from cyberwheel.blue_actions.blue_action import StandaloneAction, generate_id, BlueActionReturn
from cyberwheel.network.network_base import Network


class RestoreHost(StandaloneAction):
    """
    Restores the most recently isolated host back to the network.
    Used to recover availability after an isolation action.
    """
    def __init__(self, network: Network, configs: Dict[str, any], **kwargs) -> None:
        super().__init__(network, configs)

    def execute(self, action=None, **kwargs) -> BlueActionReturn:
        # Find isolated hosts and restore one
        isolated = [h for h in self.network.hosts.values() if h.isolated]
        if not isolated:
            return BlueActionReturn("", False, 0)

        host = isolated[0]
        # Find the subnet this host belongs to
        for subnet in self.network.subnets.values():
            hosts_on_subnet = self.network.get_all_hosts_on_subnet(subnet)
            if host in hosts_on_subnet or host.name in [h.name for h in hosts_on_subnet]:
                host.isolated = False
                self.network.connect_nodes(host.name, subnet.name)
                return BlueActionReturn(generate_id(), True, 0, target=host.name)

        # Fallback: just un-isolate without reconnecting
        host.isolated = False
        return BlueActionReturn(generate_id(), True, 0, target=host.name)
