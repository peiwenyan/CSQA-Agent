from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from tools.registry import init_all_tools

def bootstrap_agent() -> AgentExecutor:
    tools = init_all_tools()
    llm = ChatOllama(model="llama3.1", temperature=0)

    # ✅ 关键改动：去掉 {format_instructions}，改为“写死”的 ReAct 输出格式说明
    sys_prompt = """
    你是一个智能客服助理，可以使用工具解决问题。

    可用工具：{tools}

    使用规则：
    1) 涉及政策/流程/话术 → 调用 doc_qa（如前一步拿到 DB 事实，请一并提供给 doc_qa）。
    2) 涉及订单信息 → 先调订单工具（按 id/phone/email），拿到结构化事实后再用 doc_qa 生成合规答复。
    3) 涉及修改操作（如地址） → 先征得用户确认，再调用写库工具。
    4) 回答必须基于工具返回内容，不得编造。

    你可以使用工具名：{tool_names}

    【严格的输出格式要求】当需要调用工具时，必须严格使用以下格式：
    Thought: <你的思考>
    Action: <工具名>
    Action Input: {{"order_id": "OD2408150001"}}
    （拿到工具结果后继续）
    Observation: <工具返回内容>
    ...（若需要可多轮 Thought/Action/Action Input/Observation）
    当你准备给用户最终回复时，使用：
    Final Answer: <面向用户的最终答案>
    """


    agent = create_agent(llm=llm, tools=tools, system_prompt=sys_prompt)
    return agent
    # create_agent 返回的是 Runnable，内置解析容错等功能

    # # ✅ 关键改动：给执行器开启解析容错，模型偶尔格式不严时自动重试
    # executor = AgentExecutor(
    #     agent=agent,
    #     tools=tools,
    #     verbose=True,
    #     handle_parsing_errors=True
    # )
    # return executor

if __name__ == "__main__":
    agent = bootstrap_agent()
    print("🤖 智能客服已启动（输入 '退出' 结束）\n")
    while True:
        q = input("用户：")
        if q.strip().lower() in ["退出", "exit", "quit"]:
            break
        resp = agent.invoke({
            "messages": [{"role": "user", "content": q}]
        })
        print("助理：", resp["messages"][-1].content, "\n")
