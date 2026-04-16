from typing import TypedDict, Annotated, Literal, Optional, List
from langchain_core.messages import BaseMessage
import operator
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate
from langgraph.prebuilt import ToolNode
from tools.csv_reader import get_available_slots,get_patient_appointments,check_slot_availability,list_doctors_by_specialization
from tools.csv_writer import book_appointment,cancel_appointment,reschedule_appointment
from utils import sanitize_messages
from graph import AppointmentState
IntentType=Literal[
    "get_info","book","cancel","reschedule","unknown","end",
]

RouteType=Literal[
    "info_agent","booking_agent","cancellation_agent","rescheduling_agent",
    "end"
]

class SupervisorDecision(BaseModel):
    """Routing decision produced by the supervisor"""
    intent:str=Field(
        description="Classified intent. One of :get_info,book,cancel,reschedule,unknown,end"
    )
    next_agent:RouteType=Field(
        description=(
            "the agent to route to.One of info_agent, booking_agent, "
            "cancellation_agent, rescheduling_agent, end"
        )
    )
    
    reasoning:str=Field(description="Brief explanation of routing decision")


SUPERVISOR_SYSTEM="""
You are the supervisor and router for a dental appointment management system.

Your ONLY job is to analyze the user's latest message and classify their intent, then route to the correct specialist agent.

### Routing Rules 
-get_info -> info_agent : Users asks about available slots ,specilization ,schedules or general queries 
- book -> booking_agent : User wants to create / make /schedule a new appointment 
-cancel -> cancellation_agent: User wants to cancel/remove an existing appointment . 
- reschedule -> rescheduling_agent : User wants to move/change an exisitng appointment to a different time . 
-end -> end : User says goodbye ,thanks , say they are done 
- unknown       → info_agent    : Ambiguous intent; default to info_agent for clarification.

### Important 
- do not  answer the user directly . Only classify and route 
- If the user's message contains multiple intents pick the primary one 
- if the last ai message already answered the user's question and the user has no follow-up, route to end. 

Output ONLY valid JSON matching the SupervisorDecision schema.
"""

SUPERVISOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SUPERVISOR_SYSTEM),
    ("placeholder", "{messages}"),
])

def supervisor_node(state:AppointmentState)->dict:
    llm=ChatOpenAI(model="gpt-5.2").with_structured_output(SupervisorDecision)

    chain=SUPERVISOR_PROMPT  | llm 
    
    decision = chain.invoke({"messages": sanitize_messages(state["messages"])})

    return {
        "intent":decision.intent,
        "next_agent":decision.next_agent,
    }
