# LangGraph Chatbot Implementation Guide

## Overview
This guide explains how to build a conversational AI chatbot using LangGraph that can perform web searches using the Tavily Search tool. The implementation uses a state graph architecture with memory persistence.

## Architecture Overview

```
User Input → Agent (LLM) → Decision → Tools (if needed) → Agent → Response
                ↓                      ↓
            Memory Saver        Web Search Tool
```

## Step-by-Step Implementation

### Step 1: Import Dependencies

```typescript
import { ChatGroq } from "@langchain/groq";
import { MemorySaver, MessagesAnnotation, StateGraph } from "@langchain/langgraph";
import { TavilySearch } from "@langchain/tavily";
import { ToolMessage } from "@langchain/core/messages";
import readline from "node:readline/promises";
```

**What each import does:**
- `ChatGroq`: The LLM provider for generating responses
- `MemorySaver`: Stores conversation history across sessions
- `MessagesAnnotation`: Defines the state structure for message handling
- `StateGraph`: The core graph structure for workflow management
- `TavilySearch`: Web search tool for retrieving real-time information
- `ToolMessage`: Formats tool execution results
- `readline`: Handles user input from command line

### Step 2: Initialize Components

```typescript
const checkPointer = new MemorySaver();
const webSearchTool = new TavilySearch({
  maxResults: 3,
  topic: "general",
});
const tools = [webSearchTool];
```

**Component Setup:**
- **Memory Saver**: Persists conversation state across interactions
- **Tavily Search**: Configured to return max 3 results for general topics
- **Tools Array**: Contains all available tools (expandable for more tools)

### Step 3: Configure the Language Model

```typescript
const llm = new ChatGroq({
  model: "openai/gpt-oss-120b",
  temperature: 0,
  maxRetries: 2,
  apiKey: process.env.GROK_API_KEY,
}).bindTools(tools);
```

**LLM Configuration:**
- **Model**: Uses Groq's GPT-OSS 120B parameter model
- **Temperature**: Set to 0 for deterministic responses
- **Max Retries**: Attempts up to 2 retries on failure
- **Tool Binding**: Connects the LLM to available tools for function calling

### Step 4: Define Node Functions

#### A. Agent Node (LLM Caller)

```typescript
async function callModel(state: typeof MessagesAnnotation.State) {
  console.log("Calling llm...");
  const response = await llm.invoke(state.messages);
  return { messages: [response] };
}
```

**Purpose**: 
- Takes current conversation state
- Sends messages to LLM
- Returns LLM response (may include tool calls)

#### B. Tools Node (Custom Implementation)

```typescript
async function callTools(state: typeof MessagesAnnotation.State) {
  console.log("Calling tools...");
  
  const lastMessage = state.messages[state.messages.length - 1];
  
  // Check if tools need to be called
  if (!lastMessage.tool_calls || lastMessage.tool_calls.length === 0) {
    return { messages: [] };
  }

  const toolResults = [];

  // Execute each tool call
  for (const toolCall of lastMessage.tool_calls) {
    try {
      // Find matching tool
      const tool = tools.find((t) => t.name === toolCall.name);
      
      if (!tool) {
        toolResults.push(new ToolMessage({
          content: `Tool ${toolCall.name} not found`,
          tool_call_id: toolCall.id,
        }));
        continue;
      }

      // Execute tool
      const result = await tool.invoke(toolCall.args);
      
      toolResults.push(new ToolMessage({
        content: typeof result === "string" ? result : JSON.stringify(result),
        tool_call_id: toolCall.id,
      }));
    } catch (error) {
      // Handle tool execution errors
      toolResults.push(new ToolMessage({
        content: `Error: ${error.message}`,
        tool_call_id: toolCall.id,
      }));
    }
  }

  return { messages: toolResults };
}
```

**Tool Execution Process:**
1. **Extract Tool Calls**: Gets tool calls from last LLM message
2. **Validate Tools**: Checks if requested tools exist
3. **Execute Tools**: Runs each tool with provided arguments
4. **Format Results**: Converts results to ToolMessage format
5. **Error Handling**: Catches and formats any execution errors

#### C. Decision Function

```typescript
function shouldContinue(state: typeof MessagesAnnotation.State) {
  const lastMessage = state.messages[state.messages.length - 1];
  
  if (lastMessage.tool_calls && lastMessage.tool_calls.length > 0) {
    return "tools";
  }
  
  return "__end__";
}
```

**Decision Logic:**
- **Has Tool Calls**: Route to tools node for execution
- **No Tool Calls**: End the conversation turn

### Step 5: Build the State Graph

```typescript
const workflow = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addNode("tools", callTools)
  .addEdge("__start__", "agent")
  .addEdge("tools", "agent")
  .addConditionalEdges("agent", shouldContinue);
```

**Graph Structure:**
1. **Start → Agent**: Every conversation begins with the LLM
2. **Agent → Tools**: When LLM decides to use tools
3. **Tools → Agent**: After tool execution, return to LLM
4. **Agent → End**: When no more tools needed

### Step 6: Compile the Application

```typescript
const app = workflow.compile({checkpointer: checkPointer});
```

**Compilation Process:**
- **Workflow Validation**: Ensures all nodes and edges are properly connected
- **Memory Integration**: Adds conversation persistence
- **Execution Engine**: Creates runnable application

### Step 7: Main Application Loop

```typescript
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
      }, {configurable: {thread_id: "1"}});
      
      const lastMessage = finalState.messages[finalState.messages.length - 1];
      console.log("🧠:", lastMessage.content);
    } catch (error) {
      console.error("Error:", error.message);
    }
  }

  rl.close();
}
```

**Application Flow:**
1. **Initialize CLI Interface**: Set up readline for user interaction
2. **Continuous Loop**: Keep accepting user input until '/bye'
3. **Process Input**: Send user message through the graph
4. **Thread Management**: Use thread_id for conversation continuity
5. **Display Response**: Show final LLM response to user
6. **Error Handling**: Catch and display any execution errors

## Execution Flow Example

### Scenario: User asks "What's the weather like today?"

1. **User Input**: "What's the weather like today?"

2. **Agent Node**: 
   - LLM receives message
   - Decides it needs current weather information
   - Returns response with tool_calls for web search

3. **Decision Function**: 
   - Detects tool_calls in LLM response
   - Routes to "tools" node

4. **Tools Node**: 
   - Extracts search query from tool_calls
   - Executes TavilySearch with weather query
   - Returns search results as ToolMessage

5. **Back to Agent**: 
   - LLM receives original question + search results
   - Generates final response based on search data
   - No more tool_calls needed

6. **Decision Function**: 
   - No tool_calls detected
   - Routes to "__end__"

7. **Response**: User sees weather information

## Key Features

### Memory Persistence
- **Thread-based**: Each conversation has a unique thread_id
- **State Continuity**: Previous messages are remembered
- **Context Awareness**: LLM can reference earlier conversation

### Error Handling
- **Tool Failures**: Gracefully handles tool execution errors
- **Network Issues**: Retries and error messages
- **Input Validation**: Checks for required parameters

### Extensibility
- **Multiple Tools**: Easy to add more tools to the array
- **Custom Nodes**: Can add specialized processing nodes
- **Flexible Routing**: Conditional edges allow complex workflows

## Environment Setup

Ensure these environment variables are set:

```bash
export GROK_API_KEY=your_groq_api_key
export TAVILY_API_KEY=your_tavily_api_key
```

## Common Use Cases

1. **Information Retrieval**: Current events, weather, stock prices
2. **Research Assistance**: Finding recent articles or data
3. **Fact Checking**: Verifying claims with current information
4. **Conversational AI**: General chat with web-enhanced knowledge

## Troubleshooting

### Common Issues:
- **API Key Errors**: Check environment variables
- **Tool Failures**: Verify internet connection and API limits
- **Memory Issues**: Large conversations may need cleanup
- **Type Errors**: Use @ts-ignore for known compatibility issues

This implementation provides a robust foundation for building AI assistants that can seamlessly integrate real-time web information into conversations while maintaining context and conversation history.