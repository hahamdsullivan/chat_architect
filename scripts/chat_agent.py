"""
NBC Chat Agent - LangGraph-based conversation agent with guardrails.

Features:
- Multi-turn conversation history
- Off-topic guardrails
- Integration with NBCRetrievalPipeline (Qdrant + Neo4j)
- Reference document images in answers
"""

import os
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict, Any

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

# Import existing retrieval pipeline
from scripts.retrieval_pipeline import NBCRetrievalPipeline


@dataclass
class QueryCategory(Enum):
    """Query classification."""
    NBC_BUILDING = "building"  # Structural, fire, plumbing, etc.
    NBC_ACCESSIBILITY = "accessibility"
    NBC_FIRE_SAFETY = "fire_safety"
    NBC_OCCUPANCY = "occupancy"
    NBC_FOUNDATION = "foundation"
    NBC_GENERAL = "general"  # General NBC questions
    OFF_TOPIC = "off_topic"
    CLARIFICATION = "clarification"
    IMAGE_QUERY = "image_query"


@dataclass
class ConversationTurn:
    """Single conversation turn."""
    user_message: str
    assistant_message: str
    referenced_clauses: List[str]
    referenced_images: List[str]


@dataclass
class AgentState:
    """LangGraph state for conversation."""
    messages: List[BaseMessage] = field(default_factory=list)
    history: List[ConversationTurn] = field(default_factory=list)
    last_query: str = ""
    classification: QueryCategory = field(default_factory=lambda: QueryCategory.NBC_GENERAL)
    retrieved_context: str = ""
    referenced_clauses: List[str] = field(default_factory=list)
    referenced_images: List[str] = field(default_factory=list)
    is_off_topic: bool = False
    needs_clarification: bool = False


class NBCTopics:
    """Valid NBC 2016 topics for guardrails."""
    
    TOPICS = [
        "building",
        "structure",
        "fire",
        "safety",
        "plumbing",
        "foundation",
        "floor",
        "roof",
        "wall",
        "occupancy",
        "accessibility",
        "ramp",
        "stairs",
        "exit",
        "egress",
        "ventilation",
        "lighting",
        "natural light",
        "daylight",
        "toilet",
        "sanitary",
        "water",
        "drainage",
        "sewage",
        "lighting",
        "electrical",
        "air conditioning",
        "elevator",
        "lift",
        "parking",
        "setback",
        "ground coverage",
        "site coverage",
        "floor area",
        " FAR",
        "building height",
        "storey",
        "compartmentalization",
        "fire resistance",
        "wall",
        "column",
        "beam",
        "slab",
        " NBC ",
        "national building code",
        " part ",
        "section",
        "clause",
        "table",
        "figure",
        "annex",
    ]
    
    @classmethod
    def is_related(cls, query: str) -> bool:
        """Check if query is related to NBC."""
        query_lower = query.lower()
        return any(topic in query_lower for topic in cls.TOPICS)


class ConversationMemory:
    """Manages conversation history."""
    
    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.turns: List[ConversationTurn] = []
    
    def add_turn(self, turn: ConversationTurn) -> None:
        """Add a conversation turn."""
        self.turns.append(turn)
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]
    
    def get_context(self) -> str:
        """Get formatted context from history."""
        if not self.turns:
            return ""
        
        parts = ["=== Conversation History ==="]
        for i, turn in enumerate(self.turns[-5:], 1):
            parts.append(f"Q{i}: {turn.user_message}")
            parts.append(f"A{i}: {turn.assistant_message[:200]}...")
            if turn.referenced_clauses:
                parts.append(f"Clauses: {', '.join(turn.referenced_clauses)}")
        return "\n".join(parts)
    
    def get_referenced_clauses(self) -> List[str]:
        """Get all clauses referenced in conversation."""
        clauses = []
        for turn in self.turns:
            clauses.extend(turn.referenced_clauses)
        return list(set(clauses))


class QueryClassifier:
    """Classifies user queries."""
    
    KEYWORDS = {
        "accessibility": ["ramp", "lift", "elevator", "accessible", "disabled", "wheelchair"],
        "fire_safety": ["fire", "exit", "escape", "egress", "evacuation", "sprinkler", "alarm"],
        "occupancy": ["occupancy", "residential", "commercial", "industrial", "institutional"],
        "foundation": ["foundation", "soil", "bore", "pile", "raft"],
    }
    
    @classmethod
    def classify(cls, query: str) -> QueryCategory:
        """Classify query into NBC topic category."""
        query_lower = query.lower()
        
        for category, keywords in cls.KEYWORDS.items():
            if any(kw in query_lower for kw in keywords):
                return QueryCategory[category.upper()]
        
        if NBCTopics.is_related(query):
            return QueryCategory.NBC_GENERAL
        
        return QueryCategory.OFF_TOPIC


class NBCChatAgent:
    """
    LangGraph-based chat agent for NBC 2016.
    
    Flow:
    1. Classify query (on-topic / off-topic / clarification)
    2. Retrieve relevant context from Qdrant + Neo4j
    3. Generate response with clauses
    4. Store in memory
    
    Uses:
    - Qdrant: Hybrid search (dense + sparse vectors)
    - Neo4j: Cross-reference traversal
    - Reranking: BGE reranker
    """
    
    def __init__(
        self,
        retrieval_pipeline: NBCRetrievalPipeline,
        llm: Optional[ChatOpenAI] = None,
        max_history: int = 10,
    ):
        self.retrieval = retrieval_pipeline
        self.llm = llm or ChatOpenAI(
            model=os.getenv("CHAT_MODEL", "gpt-4o"),
            temperature=0.3,
        )
        self.memory = ConversationMemory(max_turns=max_history)
        
        self._build_graph()
    
    def _build_graph(self) -> None:
        """Build LangGraph workflow."""
        workflow = StateGraph(AgentState)
        
        workflow.add_node("classify", self._classify_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("off_topic_response", self._off_topic_node)
        
        workflow.set_entry_point("classify")
        
        workflow.add_conditional_edges(
            "classify",
            self._should_retrieve,
            {
                "retrieve": "retrieve",
                "off_topic": "off_topic_response",
                "clarify": END,
            },
        )
        
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)
        workflow.add_edge("off_topic_response", END)
        
        self.graph = workflow.compile()
    
    def _classify_node(self, state: AgentState) -> AgentState:
        """Classify the query."""
        last_msg = state.messages[-1].content if state.messages else ""
        state.last_query = last_msg
        
        classification = QueryClassifier.classify(last_msg)
        state.classification = classification
        state.is_off_topic = classification == QueryCategory.OFF_TOPIC
        
        if "?" in last_msg and len(last_msg.split()) < 5:
            state.needs_clarification = True
        
        return state
    
    def _should_retrieve(self, state: AgentState) -> str:
        """Determine next step based on classification."""
        if state.is_off_topic:
            return "off_topic"
        if state.needs_clarification:
            return "clarify"
        return "retrieve"
    
    def _retrieve_node(self, state: AgentState) -> AgentState:
        """Retrieve relevant context."""
        if not self.retrieval:
            return state
        
        try:
            context = self.retrieval.retrieve(state.last_query)
            
            context_parts = []
            clauses = []
            images = []
            
            for chunk in context.main_chunks[:3]:
                context_parts.append(
                    f"[Clause {chunk.metadata.clause_number}] {chunk.text[:500]}"
                )
                clauses.append(chunk.metadata.clause_number)
                if chunk.metadata.image_path:
                    images.append(chunk.metadata.image_path)
            
            for chunk in context.reference_chunks[:2]:
                context_parts.append(
                    f"[Ref Clause {chunk.metadata.clause_number}] {chunk.text[:300]}"
                )
                clauses.append(chunk.metadata.clause_number)
                if chunk.metadata.image_path:
                    images.append(chunk.metadata.image_path)
            
            state.retrieved_context = "\n\n".join(context_parts)
            state.referenced_clauses = list(set(clauses))
            state.referenced_images = images
            
        except Exception as e:
            state.retrieved_context = f"Error retrieving: {e}"
        
        return state
    
    def _generate_node(self, state: AgentState) -> AgentState:
        """Generate response using LLM."""
        history_context = self.memory.get_context()
        
        system_prompt = f"""You are an expert on the National Building Code of India 2016 (NBC 2016).
Answer questions based ONLY on the provided context. If information is not in the context, say so.

{history_context}

When answering:
1. Cite the clause number (e.g., "According to Clause 9.18.2...")
2. Reference figures/tables if relevant (e.g., "See Figure 9...")
3. Be specific about requirements, not vague
"""
        
        human_prompt = f"""Query: {state.last_query}

Context:
{state.retrieved_context}

Provide a specific answer citing the applicable NBC clauses."""
        
        try:
            response = self.llm.invoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
            )
            assistant_message = response.content
        except Exception as e:
            assistant_message = f"I found relevant information but encountered an error generating the response: {e}"
        
        turn = ConversationTurn(
            user_message=state.last_query,
            assistant_message=assistant_message,
            referenced_clauses=state.referenced_clauses,
            referenced_images=state.referenced_images,
        )
        self.memory.add_turn(turn)
        
        state.messages.append(HumanMessage(content=state.last_query))
        state.messages.append(AIMessage(content=assistant_message))
        
        return state
    
    def _off_topic_node(self, state: AgentState) -> AgentState:
        """Generate off-topic response."""
        state.messages.append(
            AIMessage(
                content=(
                    "I can only answer questions related to the "
                    "National Building Code of India 2016 (NBC 2016). "
                    "Please ask about building requirements, fire safety, "
                    "accessibility, or other NBC-related topics."
                )
            )
        )
        return state
    
    def chat(self, user_message: str) -> str:
        """
        Process user message and return assistant response.
        
        Args:
            user_message: The user's query
            
        Returns:
            Assistant's response message
        """
        state = AgentState(
            messages=[HumanMessage(content=user_message)]
        )
        
        result = self.graph.invoke(state)
        
        response = result.messages[-1].content if result.messages else "I couldn't process that query."
        return response
    
    def get_referenced_content(self) -> Dict[str, Any]:
        """Get clauses and images referenced in conversation."""
        return {
            "clauses": self.memory.get_referenced_clauses(),
            "images": [
                img for turn in self.memory.turns[-3:]
                for img in turn.referenced_images
            ],
        }
    
    def clear_history(self) -> None:
        """Clear conversation history."""
        self.memory.turns = []


class Guardrails:
    """Guardrail functions for NBC chat."""
    
    @staticmethod
    def is_valid_query(query: str) -> bool:
        """Check if query is valid NBC-related question."""
        if len(query.strip()) < 5:
            return False
        if NBCTopics.is_related(query):
            return True
        return False
    
    @staticmethod
    def get_fallback_response() -> str:
        """Get fallback response for invalid queries."""
        return (
            "I specialize in answering questions about the "
            "National Building Code of India 2016. "
            "Please ask about building structural requirements, "
            "fire safety, accessibility, or other NBC-related topics."
        )


def create_agent(retrieval_pipeline, llm: Optional[ChatOpenAI] = None) -> NBCChatAgent:
    """Factory function to create chat agent."""
    return NBCChatAgent(
        retrieval_pipeline=retrieval_pipeline,
        llm=llm,
        max_history=10,
    )