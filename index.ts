import { ChatGroq } from "@langchain/groq";
import { MemorySaver, MessagesAnnotation, StateGraph } from "@langchain/langgraph";
import { TavilySearch } from "@langchain/tavily";
import { ToolMessage } from "@langchain/core/messages";
import readline from "node:readline/promises";

// !. Initialize components
const checkPointer = new MemorySaver(); // presists conversation history accross invocations

const webSearchTool = new TavilySearch({
  maxResults: 3,
  topic: "general",
}); // custom tool

const tools = [webSearchTool]; // contain all the tools

/**
 * 1. Define node functions
 * 2. Build the graph
 * 3. Compile and invoke the graph
 */

const llm = new ChatGroq({
  model: "openai/gpt-oss-120b",
  temperature: 0,
  maxRetries: 2,
  apiKey: process.env.GROK_API_KEY,
}).bindTools(tools);

async function callModel(state: typeof MessagesAnnotation.State) {
  console.log("Calling llm...");

  const response = await llm.invoke(state.messages);

  return { messages: [response] };
}

// Custom tool node implementation to avoid the constructor issue
async function callTools(state: typeof MessagesAnnotation.State) {
  console.log("Calling tools...");

  const lastMessage = state.messages[state.messages.length - 1];

  // @ts-ignore
  if (!lastMessage.tool_calls || lastMessage.tool_calls.length === 0) {
    return { messages: [] };
  }

  const toolResults = [];
// @ts-ignore
  for (const toolCall of lastMessage.tool_calls) {
    try {
      // Find the matching tool
      const tool = tools.find((t) => t.name === toolCall.name);

      if (!tool) {
        toolResults.push(
          new ToolMessage({
            content: `Tool ${toolCall.name} not found`,
            tool_call_id: toolCall.id,
          })
        );
        continue;
      }

      // Call the tool
      const result = await tool.invoke(toolCall.args);

      toolResults.push(
        new ToolMessage({
          content: typeof result === "string" ? result : JSON.stringify(result),
          tool_call_id: toolCall.id,
        })
      );
    } catch (error) {
      console.error(`Error calling tool ${toolCall.name}:`, error);
      toolResults.push(
        new ToolMessage({
          // @ts-ignore
          content: `Error: ${error.message}`,
          tool_call_id: toolCall.id,
        })
      );
    }
  }

  return { messages: toolResults };
}

function shouldContinue(state: typeof MessagesAnnotation.State) {
  const lastMessage = state.messages[state.messages.length - 1];

  // Check if lastMessage has tool_calls and if it's an array with length > 0
  // @ts-ignore
  if (lastMessage.tool_calls && lastMessage.tool_calls.length > 0) {
    return "tools";
  }

  return "__end__";
}

/**
 * Build the Graph
 */

const workflow = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addNode("tools", callTools) // Use our custom tool handler
  .addEdge("__start__", "agent")
  .addEdge("tools", "agent")
  .addConditionalEdges("agent", shouldContinue);

/**
 * Compile and invoke the graph
 */

const app = workflow.compile({checkpointer: checkPointer});

async function main() {
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  console.log("Chat bot started! Type '/bye' to exit.");
  console.log("You can ask questions that require web search!");

  while (true) {
    const userInput = await rl.question("🔥: ");
    if (userInput === "/bye") {
      console.log("Bot: Goodbye!");
      break;
    }

    try {
      const finalState = await app.invoke({
        messages: [{ role: "user", content: userInput }],
      },{configurable:{thread_id:"1"}});
      const lastMessage = finalState.messages[finalState.messages.length - 1];
      console.log("🧠:", lastMessage.content);
    } catch (error) {
      // @ts-ignore
      console.error("Error:", error.message);
    }
  }

  rl.close();
}

main().catch(console.error);
