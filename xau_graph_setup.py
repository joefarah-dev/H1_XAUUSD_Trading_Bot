"""
XAUUSD Graph Setup — wires all agents into a LangGraph pipeline:
  Indicator ──┐
  Pattern  ───┤──► Volatility ──► Risk ──► Decision
  Trend    ───┘
"""

from langgraph.graph import END, START, StateGraph

from xau_agent_state import XAUAgentState
from indicator_agent import create_indicator_agent
from pattern_agent import create_pattern_agent
from trend_agent import create_trend_agent
from volatility_agent import create_volatility_agent
from risk_agent import create_risk_agent
from xau_decision_agent import create_xau_decision_agent
from graph_util import TechnicalTools
from xau_indicators import XAUIndicatorTools


class XAUGraphSetup:
    def __init__(self, agent_llm, graph_llm, toolkit, xau_toolkit):
        self.agent_llm = agent_llm
        self.graph_llm = graph_llm
        self.toolkit = toolkit
        self.xau_toolkit = xau_toolkit

    def set_graph(self):
        graph = StateGraph(XAUAgentState)

        # ── Create all agent nodes ──
        indicator_node = create_indicator_agent(self.graph_llm, self.toolkit)
        pattern_node = create_pattern_agent(self.agent_llm, self.graph_llm, self.toolkit)
        trend_node = create_trend_agent(self.agent_llm, self.graph_llm, self.toolkit)
        volatility_node = create_volatility_agent(self.graph_llm, self.xau_toolkit)
        risk_node = create_risk_agent(self.graph_llm, self.xau_toolkit)
        decision_node = create_xau_decision_agent(self.graph_llm)

        # ── Add nodes ──
        graph.add_node("Indicator Agent", indicator_node)
        graph.add_node("Pattern Agent", pattern_node)
        graph.add_node("Trend Agent", trend_node)
        graph.add_node("Volatility Agent", volatility_node)
        graph.add_node("Risk Agent", risk_node)
        graph.add_node("Decision Maker", decision_node)

        # ── Pipeline: sequential for now (LangGraph fan-out requires ──
        # ── all branches to write to disjoint state keys, which the  ──
        # ── original agents don't guarantee for 'messages')           ──
        graph.add_edge(START, "Indicator Agent")
        graph.add_edge("Indicator Agent", "Pattern Agent")
        graph.add_edge("Pattern Agent", "Trend Agent")
        graph.add_edge("Trend Agent", "Volatility Agent")
        graph.add_edge("Volatility Agent", "Risk Agent")
        graph.add_edge("Risk Agent", "Decision Maker")
        graph.add_edge("Decision Maker", END)

        return graph.compile()
