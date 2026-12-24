
from typing import TypedDict, Any

from langgraph.graph import StateGraph, END

from agents.resume_agent import resume_agent
from agents.skills_agent import skills_agent
from agents.experience_agent import experience_agent


# =====================================
# SHARED AGENT STATE
# =====================================

class AgentState(TypedDict):

    question: str
    retriever: Any
    llm: Any
    route: str
    answer: str
    sources: list
    mcp_tools: list


# =====================================
# SUPERVISOR AGENT
# =====================================

def supervisor_agent(state):

    question = state["question"]

    prompt = f"""
    You are a Supervisor AI Agent.

    Analyze the user's question and select
    the most appropriate specialist agent.

    Available agents:

    RESUME:
    Candidate name, email, contact details,
    education and certifications.

    SKILLS:
    Programming languages, frameworks,
    databases, cloud platforms and tools.

    EXPERIENCE:
    Previous organizations, job titles,
    employment dates and responsibilities.

    Return ONLY one of these values:

    resume
    skills
    experience

    User question: {question}
    """

    response = state["llm"].invoke(prompt)

    selected_agent = str(
        response.content
    ).strip().lower()

    # Validate routing decision
    if "skills" in selected_agent:
        route = "skills"

    elif "experience" in selected_agent:
        route = "experience"

    elif "resume" in selected_agent:
        route = "resume"

    else:
        route = "resume"

    print(f"Supervisor selected: {route}")

    return {
        "route": route
    }


# =====================================
# BUILD LANGGRAPH WORKFLOW
# =====================================

def build_multi_agent_graph():

    workflow = StateGraph(AgentState)

    # Register agents
    workflow.add_node(
        "supervisor",
        supervisor_agent
    )

    workflow.add_node(
        "resume_agent",
        resume_agent
    )

    workflow.add_node(
        "skills_agent",
        skills_agent
    )

    workflow.add_node(
        "experience_agent",
        experience_agent
    )

    # Starting node
    workflow.set_entry_point("supervisor")

    # Conditional routing
    workflow.add_conditional_edges(

        "supervisor",

        lambda state: state["route"],

        {
            "resume": "resume_agent",
            "skills": "skills_agent",
            "experience": "experience_agent"
        }

    )

    # End workflow after specialist execution
    workflow.add_edge(
        "resume_agent",
        END
    )

    workflow.add_edge(
        "skills_agent",
        END
    )

    workflow.add_edge(
        "experience_agent",
        END
    )

    # Compile graph
    return workflow.compile()
