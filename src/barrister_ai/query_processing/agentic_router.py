


import typing
from typing import Dict, Any, Literal, TypedDict, Final
from langgraph.graph import StateGraph, START, END
from barrister_ai.query_processing.classifier import IntentClassifier
from barrister_ai.agents.summarisation_agent import SummarisationAgent
from barrister_ai.agents.citation_agent import CitationValidationAgent
from barrister_ai.agents.precedent_agent import PrecedentSearchAgent

# Define the state shape that will be passed between nodes
# class AgentState(TypedDict):
#     rewritten_query: str
#     original_query: str  # Kept to track the history if rewritten
#     intent_result: str
#     result: str
#     metadata: Dict[str, Any]

class GraphState(TypedDict):
    original_query: str
    rewritten_query: str
    intent_result: dict[str, Any]
    final_result: dict[str, Any]

MAX_RETRY: Final[int] = 2

# Minimum classifier confidence needed to dispatch to an agent. Queries scoring
# below this are treated as irrelevant. Confidence between this floor and 0.7
# (e.g. a bare citation such as "Section 138 of the NI Act") still follows the
# top predicted intent instead of being rejected.
MIN_INTENT_CONFIDENCE: Final[float] = 0.5

# Nodes
QUERY_INTENT_NODE: Final[str] = "query_intent"
QUERTY_REWRITTER_NODE: Final[str] = "query_rewriter"
CITATION_VALIDATION_NODE: Final[str] = "citation_validation"
CASE_SUMMARIZATION_NODE: Final[str] = "case_summarization"
PRECEDENT_SEARCH_NODE: Final[str] = "precedent_search"
IRRELEVANT_QUERY_NODE: Final[str] = "irrelevant_query"


class LegalAgenticWorkflow:
    # --- 1. Query Intent Agent (Router Node) ---
    def query_intent_node(self, state: GraphState) -> Dict[str, Any]:
        query = state["original_query"].lower()
        print(f"[Query_Intent] Analyzing query: '{query}'")
        
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("query must be a non-empty string.")
        classifier = IntentClassifier()
        intent_result = classifier.classify(cleaned)
        print(f"[Query_Intent] Decided intent: {intent_result}")
        return {"intent_result": intent_result}

    # Conditional routing helper function
    def route_by_intent(self, state: GraphState) -> Literal["citation_validation", "case_summarization", "precedent_search", "Irrelevant -> End"]:
        print(f"------- route_by_intent-------")
        intent = state["intent_result"]
        print(f" found intent = {intent}")
        confidence = intent["confidence"]
        if confidence >= MIN_INTENT_CONFIDENCE:
            return intent["intent"].lower()
        return "Irrelevant -> End"

    # --- 2. Query Rewriter Agent Node (New) ---
    def query_rewriter_node(self, state: GraphState) -> Dict[str, Any]:
        print(f"[Query_Rewriter] Query did not match any intent: '{state['original_query']}'")
        return {}
        # # Here you would typically call an LLM to rewrite/clarify the query for better matching.
        # # For this demo, we mock-rewrite an unclear query to map to precedent search.
        # rewritten_query = "Find precedents related to: " + state["query"]
        # print(f"[Query_Rewriter] Rewrote query to: '{rewritten_query}'")
        # return {
        #     "query": rewritten_query,
        #     "original_query": state["query"]
        # }

    # --- 3. Citation Validation Agent Node ---
    def citation_validation_node(self, state: GraphState) -> Dict[str, Any]:
        print("[Citation_validation] Executing citation validation logic...")
        result = CitationValidationAgent().run(state["original_query"], state["intent_result"])
        return {"final_result": result}

    # --- 4. Case Summarization Agent Node ---
    def case_summarization_node(self, state: GraphState) -> Dict[str, Any]:
        print("[Case_summarization] Executing summarization logic...")
        result = SummarisationAgent().run(state["original_query"], state["intent_result"])
        return {"final_result": result}

    # --- 5. Precedent Search Agent Node ---
    def precedent_search_node(self, state: GraphState) -> Dict[str, Any]:
        print("[Precedent_search] Searching historical judgements...")
        result = PrecedentSearchAgent().run(state["original_query"], state["intent_result"])
        return {"final_result": result}

    def query_not_relevant(self, state: GraphState) -> Dict[str, Any]:
        print("\n🚫 IRRELEVANT / LOW-CONFIDENCE QUERY DETECTED")
        msg = "Query not relevant to the uploaded document."
        return {"final_result": {"agent": "IrrelevantQueryHandler", "answer": msg}}

    def create_agentic_graph(self):
        # Initialize StateGraph
        workflow = StateGraph(GraphState)

        # Add nodes to graph
        workflow.add_node(QUERY_INTENT_NODE, self.query_intent_node)
        workflow.add_node(QUERTY_REWRITTER_NODE, self.query_rewriter_node)
        workflow.add_node(CITATION_VALIDATION_NODE, self.citation_validation_node)
        workflow.add_node(CASE_SUMMARIZATION_NODE, self.case_summarization_node)
        workflow.add_node(PRECEDENT_SEARCH_NODE, self.precedent_search_node)
        workflow.add_node(IRRELEVANT_QUERY_NODE, self.query_not_relevant)

        # Set the starting entry point
        workflow.add_edge(START, QUERY_INTENT_NODE)

        # Add conditional edges from 'query_intent' based on router decisions
        workflow.add_conditional_edges(
            QUERY_INTENT_NODE,
            self.route_by_intent,
            {
                "citation_validation": CITATION_VALIDATION_NODE,
                "case_summarization": CASE_SUMMARIZATION_NODE,
                "precedent_search": PRECEDENT_SEARCH_NODE,
                "query_rewriter": QUERTY_REWRITTER_NODE,
                "Irrelevant -> End": IRRELEVANT_QUERY_NODE
            }
        )

        # The rewriter is not wired back to query_intent: that looped forever
        # because the rewrite logic is not implemented yet.
        workflow.add_edge(QUERTY_REWRITTER_NODE, END)

        # Connect execution sub-agents to the terminal end of graph
        workflow.add_edge(CITATION_VALIDATION_NODE, END)
        workflow.add_edge(CASE_SUMMARIZATION_NODE, END)
        workflow.add_edge(PRECEDENT_SEARCH_NODE, END)
        workflow.add_edge(IRRELEVANT_QUERY_NODE, END)
        # Compile the workflow
        self.app = workflow.compile()
        print("---- Agentic Workflow created ---")

    def process_query(self, query: str) -> dict[str, Any]:
        input_data = {
            "rewritten_query": "",
            "original_query": query,
            "intent_result": {},
            "final_result": {}

        }
        print("--- Starting Graph Run ---")
        self.create_agentic_graph()
        final_state = self.app.invoke(input_data)
        print(f"final state =  {final_state}")
        return final_state