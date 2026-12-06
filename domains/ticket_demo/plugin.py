"""工单示例业务插件：挂载专属读写工具、配置与提示词，不修改底座核心代码。"""

from agent_runtime.contracts.plugins import AgentPlugin

from domains.ticket_demo.tools import (
    TicketStore,
    registered_create_ticket,
    registered_get_ticket,
)

DEFAULT_TICKET_STORE = TicketStore()


def build_ticket_plugin(store: TicketStore | None = None) -> AgentPlugin:
    target = store if store is not None else TicketStore()
    return AgentPlugin(
        name="ticket-demo-domain",
        agent_id="ticket_demo",
        config_path="config/agents/ticket_demo.json",
        prompt_dir="config/prompts/ticket_demo",
        read_tools=(registered_get_ticket(target),),
        write_tools=(registered_create_ticket(target),),
    )


plugin = build_ticket_plugin(DEFAULT_TICKET_STORE)
