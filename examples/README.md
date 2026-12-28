# LLM Program Examples

This directory contains example LLM programs demonstrating various use cases and capabilities of the `llmprogram` package.

## Available Examples

### 📝 Text Processing

#### 1. **Sentiment Analysis** (`sentiment_analysis.yaml`)
Analyzes the sentiment of text input and returns structured sentiment scores.

**Features:**
- Sentiment classification (positive, negative, neutral)
- Confidence scores from -1 to 1
- JSON schema validation

**Usage:**
```bash
# CLI
llmprogram run sentiment_analysis.yaml --input-json '{"text": "I love this product!"}'

# Python
python run_sentiment_analysis.py
```

#### 2. **Text Summarizer** (`text_summarizer.yaml`)
Creates concise, informative summaries of long texts with key points extraction.

**Features:**
- Configurable summary length
- Key points extraction
- Word count statistics
- Compression ratio analysis

**Usage:**
```bash
# CLI with file input
llmprogram run text_summarizer.yaml --inputs text_summarizer_inputs.json

# Python example
python run_text_summarizer.py
```

### 🔍 Data Extraction

#### 3. **Data Extractor** (`data_extractor.yaml`)
Extracts structured information from unstructured text with confidence scores.

**Features:**
- People, organizations, locations extraction
- Dates, money amounts, contact information
- Confidence scoring for each entity
- Customizable extraction types

**Usage:**
```bash
# CLI
llmprogram run data_extractor.yaml --inputs data_extractor_inputs.json

# Python example
python run_data_extractor.py
```

### ❓ Question Answering

#### 4. **Question Answerer** (`question_answerer.yaml`)
Answers questions based on provided context with citations and confidence levels.

**Features:**
- Context-based question answering
- Citation extraction from source material
- Multiple answer styles (brief, detailed, bullet points)
- Confidence scoring and answerability assessment

**Usage:**
```bash
# CLI
llmprogram run question_answerer.yaml --inputs question_answerer_inputs.json

# Python example
python run_question_answerer.py
```

### 💻 Code Generation

#### 5. **Code Generator** (`code_generator.yaml`)
Generates code snippets based on natural language descriptions.

**Features:**
- Multi-language code generation
- Documentation and comments
- Error handling patterns

#### 6. **Email Generator** (`email_generator.yaml`)
Creates professional emails based on context and requirements.

**Features:**
- Professional tone adaptation
- Subject line generation
- Context-aware content

### 🛠️ Meta Tools

#### 7. **YAML Generator** (`yaml_generator.yaml`)
Generates new LLM program YAML configurations based on descriptions.

**Features:**
- AI-assisted program creation
- Schema generation
- Template creation

## Running Examples

### Prerequisites

1. Install the package:
```bash
pip install llmprogram
# or for development
poetry install
```

2. Set your OpenAI API key:
```bash
export OPENAI_API_KEY='your-api-key-here'
```

### Command Line Interface

#### Basic Usage
```bash
# Run with JSON input
llmprogram run program.yaml --input-json '{"key": "value"}'

# Run with input file
llmprogram run program.yaml --inputs input_file.json

# Run with streaming output
llmprogram run program.yaml --inputs input_file.json --stream

# Save output to file
llmprogram run program.yaml --inputs input_file.json --output results.json
```

#### Batch Processing
```bash
# Process multiple inputs
llmprogram run program.yaml --inputs batch_inputs.json
```

Where `batch_inputs.json` contains an array of input objects:
```json
[
  {"text": "First input"},
  {"text": "Second input"},
  {"text": "Third input"}
]
```

### Python API

#### Basic Usage
```python
import asyncio
from llmprogram import LLMProgram

async def main():
    async with LLMProgram('program.yaml') as program:
        result = await program(key="value")
        print(result)

asyncio.run(main())
```

#### Batch Processing
```python
async def batch_example():
    async with LLMProgram('program.yaml') as program:
        inputs = [
            {"text": "First input"},
            {"text": "Second input"}
        ]
        results = await program.batch_process(inputs)
        return results
```

#### Streaming
```python
async def streaming_example():
    async with LLMProgram('program.yaml') as program:
        async for chunk in program.stream(text="Hello"):
            if chunk['type'] == 'content':
                print(chunk['data'])
```

#### Configuration Options
```python
program = LLMProgram(
    'program.yaml',
    enable_cache=True,
    redis_url="redis://localhost:6379",
    cache_ttl=3600,
    api_key="custom-api-key",
    base_url="https://custom-openai-endpoint.com"
)
```

### Web API

Start the web service:
```bash
llmprogram-web --directory examples --port 8000
```

Then use HTTP requests:
```bash
# List available programs
curl http://localhost:8000/programs

# Run a program
curl -X POST http://localhost:8000/programs/sentiment_analysis/run \
  -H "Content-Type: application/json" \
  -d '{"inputs": {"text": "I love this!"}}'

# Get analytics
curl http://localhost:8000/analytics/llm-calls
```

## Creating Custom Programs

### 1. Using the YAML Generator
```bash
llmprogram generate-yaml "Create a program that classifies customer feedback" \
  --example-input "The service was slow but the food was great" \
  --example-output '{"service": "negative", "food": "positive", "overall": "mixed"}' \
  --output feedback_classifier.yaml
```

### 2. Manual Creation

Create a YAML file with the following structure:

```yaml
name: my_program
description: Description of what the program does
version: 1.0.0

model:
  provider: openai
  name: gpt-4-turbo-preview
  temperature: 0.7
  max_tokens: 500
  response_format: json_object

system_prompt: |
  You are a helpful assistant...

input_schema:
  type: object
  required:
    - field_name
  properties:
    field_name:
      type: string
      description: Description of the field

output_schema:
  type: object
  required:
    - result
  properties:
    result:
      type: string
      description: The output result

template: |
  Process this input: {{field_name}}
```

## Analytics and Monitoring

For a standalone SQLite example that counts `program_logs` rows by UTC date without starting a model or service, see
[Count program logs by UTC date with SQLite](sqlite-utc-daily-count.md).

### View Analytics
```bash
# Show all analytics
llmprogram analytics

# Filter by program
llmprogram analytics --program sentiment_analysis

# Filter by model
llmprogram analytics --model gpt-4
```

### Generate Training Datasets
```bash
# Generate dataset from program logs
llmprogram generate-dataset program.db training_dataset.jsonl
```

## Best Practices

### 1. Schema Design
- Use detailed descriptions for input/output fields
- Include validation constraints (min/max values, string lengths)
- Define clear required vs optional fields

### 2. Prompt Engineering
- Write clear, specific system prompts
- Use examples in prompts when helpful
- Test with various inputs to ensure robustness

### 3. Error Handling
- Design schemas to catch invalid inputs early
- Handle edge cases in your prompts
- Use appropriate temperature settings for consistency

### 4. Performance Optimization
- Enable caching for repeated operations
- Use appropriate model sizes for your use case
- Monitor token usage for cost optimization

### 5. Security
- Validate all inputs thoroughly
- Don't include sensitive data in prompts
- Use environment variables for API keys

## Troubleshooting

### Common Issues

1. **"Program file not found"**
   - Check the file path is correct
   - Ensure the YAML file exists and is readable

2. **"Input validation failed"**
   - Verify input matches the `input_schema`
   - Check required fields are provided

3. **"Output validation failed"**
   - The LLM response doesn't match `output_schema`
   - Try adjusting the system prompt for clearer output format

4. **"Failed to parse LLM response as JSON"**
   - Ensure `response_format: json_object` is set in model config
   - Verify the system prompt instructs JSON output

### Getting Help

- Check the main project README for installation issues
- Review the API documentation for advanced usage
- Open an issue on GitHub for bugs or feature requests

## Contributing Examples

We welcome contributions of new example programs! To contribute:

1. Create a new YAML program file
2. Add corresponding input examples
3. Create a Python demonstration script
4. Update this README with documentation
5. Submit a pull request

### Example Contribution Checklist
- [ ] YAML program file with proper schema validation
- [ ] Sample input JSON file
- [ ] Python demo script with error handling
- [ ] Documentation in this README
- [ ] Tests for the new example (optional but appreciated)
