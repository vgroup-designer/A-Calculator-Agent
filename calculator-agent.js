import "dotenv/config";
import readline from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import Anthropic from "@anthropic-ai/sdk";

if (!process.env.ANTHROPIC_API_KEY) {
  console.error("Missing ANTHROPIC_API_KEY — add it to .env and try again.");
  process.exit(1);
}

const MODEL = "claude-sonnet-5";
const MAX_TOKENS = 1024;

const client = new Anthropic(); // reads ANTHROPIC_API_KEY from the environment

/** @type {Anthropic.Tool[]} */
const tools = [
  {
    name: "calculate",
    description:
      "Perform an exact arithmetic operation on two numbers. Always use this tool for arithmetic instead of computing the answer yourself.",
    input_schema: {
      type: "object",
      properties: {
        operation: {
          type: "string",
          enum: ["add", "subtract", "multiply", "divide"],
          description: "The arithmetic operation to perform.",
        },
        a: { type: "number", description: "The left-hand operand." },
        b: { type: "number", description: "The right-hand operand." },
      },
      required: ["operation", "a", "b"],
      additionalProperties: false,
    },
  },
];

/**
 * Executes the calculation locally so the result never comes from the model.
 * Returns a tool_result content block for the given tool_use id.
 * @param {string} toolUseId
 * @param {unknown} rawInput
 * @returns {Anthropic.ToolResultBlockParam}
 */
function runCalculate(toolUseId, rawInput) {
  const error = (message) => ({
    type: "tool_result",
    tool_use_id: toolUseId,
    content: message,
    is_error: true,
  });

  const { operation, a, b } = rawInput ?? {};

  if (typeof a !== "number" || typeof b !== "number" || !Number.isFinite(a) || !Number.isFinite(b)) {
    return error("Both 'a' and 'b' must be finite numbers.");
  }

  let result;
  switch (operation) {
    case "add":
      result = a + b;
      break;
    case "subtract":
      result = a - b;
      break;
    case "multiply":
      result = a * b;
      break;
    case "divide":
      if (b === 0) {
        return error("Cannot divide by zero.");
      }
      result = a / b;
      break;
    default:
      return error(`Unknown operation: ${String(operation)}`);
  }

  console.log(`  [tool] calculate(${operation}, ${a}, ${b}) = ${result}`);

  return {
    type: "tool_result",
    tool_use_id: toolUseId,
    content: String(result),
  };
}

/** @param {Anthropic.Message} response */
function printText(response) {
  const text = response.content
    .filter((block) => block.type === "text")
    .map((block) => block.text)
    .join("\n")
    .trim();
  if (text) console.log(`Claude: ${text}`);
}

/** @type {Anthropic.MessageParam[]} */
const messages = [];

const rl = readline.createInterface({ input, output });
rl.setPrompt("You: ");

console.log('Calculator agent ready. Ask a math question, or type "exit" to quit.\n');
rl.prompt();

try {
  // Async iteration pauses stdin between turns, so nothing is dropped while an
  // API call is in flight, and EOF (Ctrl+D or piped input) ends the loop cleanly.
  for await (const rawLine of rl) {
    const line = rawLine.trim();
    if (!line) {
      rl.prompt();
      continue;
    }
    if (["exit", "quit"].includes(line.toLowerCase())) break;

    const historyMark = messages.length;
    messages.push({ role: "user", content: line });

    try {
      let response = await client.messages.create({
        model: MODEL,
        max_tokens: MAX_TOKENS,
        tools,
        tool_choice: { type: "auto" },
        messages,
      });

      // Keep servicing tool calls until Claude answers in prose.
      while (response.stop_reason === "tool_use") {
        messages.push({ role: "assistant", content: response.content });
        printText(response);

        // All tool_result blocks for one assistant turn go in a single user message.
        const toolResults = response.content
          .filter((block) => block.type === "tool_use")
          .map((block) => runCalculate(block.id, block.input));

        messages.push({ role: "user", content: toolResults });

        response = await client.messages.create({
          model: MODEL,
          max_tokens: MAX_TOKENS,
          tools,
          tool_choice: { type: "auto" },
          messages,
        });
      }

      messages.push({ role: "assistant", content: response.content });
      printText(response);
    } catch (err) {
      // Roll the whole failed turn back so the history stays valid (no orphaned tool_use).
      messages.length = historyMark;
      if (err instanceof Anthropic.RateLimitError) {
        console.error("Rate limited — wait a moment and try again.");
      } else if (err instanceof Anthropic.AuthenticationError) {
        console.error("Authentication failed — check ANTHROPIC_API_KEY in .env.");
      } else if (err instanceof Anthropic.APIError) {
        console.error(`API error ${err.status}: ${err.message}`);
      } else {
        console.error(`Unexpected error: ${err.message}`);
      }
    }

    console.log();
    rl.prompt();
  }
} finally {
  rl.close();
}
