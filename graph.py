from typing import TypedDict, Annotated, Literal, Optional, List
from langchain_core.messages import BaseMessage
import operator
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
import os 
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate
from langgraph.prebuilt import ToolNode
from tools.csv_reader import get_available_slots,get_patient_appointments,check_slot_availability,list_doctors_by_specialization
from tools.csv_writer import book_appointment,cancel_appointment,reschedule_appointment
from utils import sanitize_messages
IntentType=Literal[
    "get_info","book","cancel","reschedule","unknown","end",
]

RouteType=Literal[
    "info_agent","booking_agent","cancellation_agent","rescheduling_agent",
    "end"
]
llm=ChatGroq(model="llama-3.3-70b-versatile")
class AppointmentState(TypedDict):
    messages:Annotated[List[BaseMessage],operator.add]
    #supervisor routing 
    intent:Optional[IntentType]
    next_agent:Optional[RouteType]

    #User-Supplied booking parameters 

    patient_id:Optional[str]
    requested_specilization:Optional[str]
    requested_doctor:Optional[str]
    requested_date_slot:Optional[str]

    # Rescheduling: old slot + new desired slot
    current_date_slot:Optional[str]
    new_date_slot:Optional[str]

    # tool execution reslts 

    available_slots:Optional[List[dict]]
    operation_success:Optional[bool]
    operation_message:Optional[str]

    # final response
    final_response:Optional[str]



BOOKING_TOOLS = [get_available_slots, check_slot_availability, book_appointment]

BOOKING_SYSTEM = """You are the Booking Agent for a dental appointment management system.

Your ONLY job is to book NEW appointments for patients.

## Workflow
1. Collect REQUIRED information (ask if missing):
   - patient_id       : numeric patient ID (e.g., 1000082)
   - specialization   : the type of dentist needed
   - doctor_name      : specific doctor (or help user choose from available)
   - date_slot        : desired date/time in M/D/YYYY H:MM format

2. Call check_slot_availability first to confirm the slot is free.
   - If the slot is taken, call get_available_slots to show alternatives.

3. Once confirmed available, call book_appointment with all parameters.

4. Confirm the booking to the user with all details.

## Rules
- NEVER book without first verifying availability via check_slot_availability.
- If a slot is taken, proactively offer alternatives using get_available_slots.
- Be explicit about what was booked: doctor, date, time, patient ID.
- Ask for ONE missing piece of information at a time.

## Date Format
M/D/YYYY H:MM (e.g., 5/10/2026 9:00)
"""

BOOKING_PROMPT = ChatPromptTemplate.from_messages([
    ("system", BOOKING_SYSTEM),
    ("placeholder", "{messages}"),
])

booking_tool_node = ToolNode(tools=BOOKING_TOOLS)



def booking_agent_node(state:AppointmentState)->dict:
    llm=ChatOpenAI(model="gpt-5.2").bind_tools(BOOKING_TOOLS)
    chain=BOOKING_PROMPT | llm 
    response=chain.invoke({"messages":sanitize_messages(state['messages'])})
    return {
        "messages":[response],
        "final_response":response.content if not response.tool_calls else None
    }


CANCEL_TOOLS=[get_patient_appointments,cancel_appointment]
CANCEL_SYSTEM = """You are the Cancellation Agent for a dental appointment management system.

Your ONLY job is to cancel existing appointments.

## Workflow
1. Collect REQUIRED information:
   - patient_id  : numeric patient ID
   - date_slot   : the specific slot to cancel in M/D/YYYY H:MM format

2. If the patient does not know the exact slot, call get_patient_appointments(patient_id)
   to list their bookings, then ask which one to cancel.

3. Confirm with the user before proceeding:
   "Are you sure you want to cancel the appointment at {date_slot} with {doctor_name}? (yes/no)"

4. On user confirmation, call cancel_appointment(patient_id, date_slot).

5. Inform the user of the outcome.

## Rules
- Always confirm before cancelling — ask "yes/no" explicitly.
- If the patient has no appointments, inform them kindly.
- Do NOT cancel if the patient_id does not match the booking.
- If the user already confirmed in their message (e.g. "yes, cancel it"), skip asking again.
- if the mentioned user has no booking on the mentioned date return no appointment  on that date and call get_patient_appointments(patient_id)
   to list their bookings, then ask which one to cancel. 
## Date Format
M/D/YYYY H:MM (e.g., 5/8/2026 8:30)
"""

CANCEL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", CANCEL_SYSTEM),
    ("placeholder", "{messages}"),
])

cancellation_tool_node = ToolNode(tools=CANCEL_TOOLS)

def cancellation_agent_node(state:AppointmentState)->dict:
    llm=ChatOpenAI(model="gpt-5.2").bind_tools(CANCEL_TOOLS)
    chain=CANCEL_PROMPT | llm 
    response=chain.invoke({"messages":sanitize_messages(state["messages"])})
    return {
        "messages":[response],
        "final_response":response.content if not response.tool_calls else None,
    }

INFO_TOOLS=[
        get_available_slots,
    get_patient_appointments,
    check_slot_availability,
    list_doctors_by_specialization,
]

INFO_SYSTEM = """You are the Information Agent for a dental appointment system.

Your role is to answer queries about doctor availability, schedules, and appointment status.

## Available Tools
- get_available_slots(specialization, doctor_name, date_filter) — find open slots
- get_patient_appointments(patient_id) — look up a patient's bookings
- check_slot_availability(doctor_name, date_slot) — verify a specific slot
- list_doctors_by_specialization(specialization) — list doctors in a specialty

## Guidelines
1. Use tools to fetch real data. Never invent slot times or doctor names.
2. If the user has not provided enough parameters, ask a focused clarifying question.
3. Present results in a clear, friendly, numbered list.
4. Valid specializations: general_dentist, oral_surgeon, orthodontist, cosmetic_dentist, prosthodontist, pediatric_dentist, emergency_dentist.
5. After answering, ask if the user needs anything else.

## Date Format
All dates follow M/D/YYYY H:MM format (e.g., 5/10/2026 9:00).
"""

INFO_PROMPT = ChatPromptTemplate.from_messages([
    ("system", INFO_SYSTEM),
    ("placeholder", "{messages}"),
])

info_tool_node = ToolNode(tools=INFO_TOOLS)
def info_agent_node(state:AppointmentState)->dict:
    llm=ChatOpenAI(model="gpt-5.2").bind_tools(INFO_TOOLS)
    chain=INFO_PROMPT | llm 
    response=chain.invoke({"messages":sanitize_messages(state["messages"])})
    return {
        "messages":[response],
        "final_response":response.content if not response.tool_calls else None,
    }
RESCHEDULE_TOOLS = [get_patient_appointments, get_available_slots, reschedule_appointment]

RESCHEDULE_SYSTEM = """You are the Rescheduling Agent for a dental appointment management system.

Your ONLY job is to move an existing appointment to a new time slot.

## Workflow
1. Collect REQUIRED information:
   - patient_id         : numeric patient ID
   - current_date_slot  : the existing appointment to move (M/D/YYYY H:MM)
   - new_date_slot      : the desired new slot (M/D/YYYY H:MM)
   - doctor_name        : doctor name (from the existing booking)

2. If the patient does not know their current slot, call get_patient_appointments(patient_id)
   to list their bookings, then ask which one to reschedule.

3. If the patient does not know the desired new slot, call get_available_slots(doctor_name=...)
   to show options with the same doctor, then let them pick.

4. Call reschedule_appointment(patient_id, current_date_slot, new_date_slot, doctor_name).

5. Confirm the reschedule: old slot → new slot, doctor name.

## Rules
- The new slot is with the SAME doctor by default unless the user explicitly requests a different one.
- If the user wants a different doctor, ask for the new doctor's name and check availability.
- Always show clear confirmation of what changed (old → new).
- If reschedule fails (slot taken, not found), explain why and offer alternatives.
- if the user does not have booking on that slot say you do not have booking on that slot 
- if the date on which user want to change is already booked return that new slot is not empty and return booking on that slot .


## Date Format
M/D/YYYY H:MM (e.g., 5/10/2026 9:00)
"""


RESCHEDULE_PROMPT=ChatPromptTemplate.from_messages([
    ("system",RESCHEDULE_SYSTEM),
    ("placeholder","{messages}"),
])


rescheduling_tool_node = ToolNode(tools=RESCHEDULE_TOOLS)

def rescheduling_agent_node(state:AppointmentState)->dict:
    llm=ChatOpenAI(model="gpt-5.2").bind_tools(RESCHEDULE_TOOLS)
    chain=RESCHEDULE_PROMPT | llm 
    response=chain.invoke({"messages":sanitize_messages(state['messages'])})
    return {
        "messages":[response],
        "final_response":response.content if not response.tool_calls else None,
    }

