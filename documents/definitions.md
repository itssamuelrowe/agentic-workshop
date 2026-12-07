# **Introduction to Generative AI and Prompt Engineering**

## **1. What is Generative AI?**

**Generative AI (GenAI)** is a type of artificial intelligence that can create new content based on the instructions and information provided by a user.

It learns patterns from large amounts of existing data and uses those patterns to generate new outputs.

**Examples of what Generative AI can create:**

- Text: Emails, reports, articles and summaries.
- Images: Illustrations, logos and designs.
- Audio: Music, speech and sound effects.
- Video: Short videos and animations.
- Code: Programs, scripts and applications.

**Popular Generative AI tools:**

- ChatGPT
- Google Gemini
- Microsoft Copilot
- Claude
- Midjourney

**Example:**

User: "Write a professional email requesting leave for two days."

Generative AI produces a suitable email based on the instruction.

## **2. What is a Prompt?**

A **prompt** is an instruction, question or input given to a Generative AI tool to get a desired response.

In simple terms, a prompt tells AI what you want it to do.

Specific prompts provide more context, clarity, and direction, making it easier for AI to understand what you actually want.

Think of it this way:

A vague prompt leaves room for assumptions. A specific prompt reduces those assumptions.
Example
Vague prompt:
"Write an email."

The AI doesn't know:
- Who the recipient is.
- What the email is about.
- What tone to use.
- What outcome you want.
Specific prompt:
"Write a professional but friendly email to my manager requesting two days of leave next week. Keep it under 100 words."

Now the AI knows:
- The audience.
- The purpose.
- The tone.
- The length.
- The desired outcome.
Why specificity improves responses
1. Less ambiguity: The AI has fewer possible interpretations.
2. Better context: It understands the situation more accurately.
3. Clearer expectations: It knows what the final answer should look like.
4. Greater relevance: It can focus on what matters instead of providing generic information.
5. Fewer revisions: The first response is more likely to match your expectations.

**Example:**

Prompt: "Explain cloud computing in simple terms with three real-world examples."

AI generates an explanation based on the prompt.

**Good prompt vs. Bad prompt**

| Bad prompt           | Good prompt                                                     |
| -------------------- | --------------------------------------------------------------- |
| Explain AI           | Explain AI in simple terms for beginners                        |
| Write an email       | Write a professional email requesting a project update          |
| Tell me about Python | Explain Python programming with five beginner-friendly examples |

The more specific the prompt, the more relevant the response is likely to be.

## **3. Zero-Shot, One-Shot and Few-Shot Prompting**

These techniques describe how many examples you provide to AI before asking it to perform a task.

### **A. Zero-Shot Prompting**

You give AI an instruction without providing any examples.

**Example:**

Prompt:

"Classify the following review as Positive, Negative or Neutral:

'The product quality is excellent.'"

Expected output:

`Positive`

**When to use:** Simple and common tasks where AI can understand the instruction without examples.

### **B. One-Shot Prompting**

You provide one example to show AI how to perform the task.

**Example:**

Prompt:

"Classify customer feedback.

Example:\
Feedback: 'The delivery was very late.'\
Category: Negative

Now classify:\
Feedback: 'The product quality is excellent.'"

Expected output:

`Category: Positive`

**When to use:** When you want AI to follow a particular pattern or approach.

### **C. Few-Shot Prompting**

You provide two or more examples to guide AI before asking it to perform the task.

**Example:**

Prompt:

"Classify customer feedback.

Example 1:\
Feedback: 'Excellent service.'\
Category: Positive

Example 2:\
Feedback: 'Very poor experience.'\
Category: Negative

Example 3:\
Feedback: 'The product is okay.'\
Category: Neutral

Now classify:\
Feedback: 'I am extremely happy with the purchase.'"

Expected output:

`Category: Positive`

**When to use:** When consistency and a specific output pattern are important.

### **Comparison**

| Technique | Number of examples |
| --------- | ------------------ |
| Zero-Shot | 0                  |
| One-Shot  | 1                  |
| Few-Shot  | 2 or more          |

## **4. Role, Context, Task, Constraints and Format**

These are five important elements used to create effective prompts.

**1. Role – Who should AI act as?**

Defines the identity or expertise AI should adopt.

Example: "Act as an experienced HR manager."

**2. Context – What is the background?**

Provides information that helps AI understand the situation.

Example: "I am preparing for a job interview for a software developer position."

**3. Task – What should AI do?**

Clearly explains the activity AI needs to perform.

Example: "Prepare 10 common interview questions."

**4. Constraints – What rules should AI follow?**

Defines limitations and requirements.

Example:

- Use simple English.
- Keep each answer under 100 words.
- Avoid technical jargon.

**5. Format – How should the output look?**

Specifies the desired presentation.

Example:\
"Present the questions and answers in a two-column table."

### **Complete prompt example**

Combining all five elements:

Good prompt

**Role:** Act as an experienced HR interviewer.

**Context:** I am preparing for a software developer interview.

**Task:** Generate 10 common interview questions with answers.

**Constraints:** Use simple English. Keep each answer under 100 words.

**Format:** Present the output in a table with Question and Answer columns.

This structure helps AI understand exactly what you expect.

## **5. Structured Outputs and Prompt Templates**

### **A. Structured Outputs**

Structured output means asking AI to return information in a predefined format rather than unorganized paragraphs.

Common structured output formats include:

- Tables
- JSON
- XML
- CSV
- Lists

**Example:**

Prompt:

"Provide details of three programming languages in JSON format, including language name, purpose and difficulty level."

Expected output:

```
[
  {
    "language": "Python",
    "purpose": "Data Science",
    "difficulty": "Beginner"
  },
  {
    "language": "Java",
    "purpose": "Application Development",
    "difficulty": "Intermediate"
  },
  {
    "language": "JavaScript",
    "purpose": "Web Development",
    "difficulty": "Beginner"
  }
]
```

**Why use structured outputs?**

- Easy to read and understand.
- Consistent responses.
- Easier data processing.
- Useful for automation and software applications.

### **B. Prompt Templates**

A prompt template is a reusable prompt structure containing placeholders that can be replaced with different values.

**Example:**

**Reusable prompt template**

"Act as a . Explain  in  for . Provide  examples in ."

**Filled example**

Role: Teacher

Topic: Machine Learning

Language: English

Audience: Beginners

Number: 5

Format: Bullet points

**Benefits of prompt templates:**

- Save time.
- Reuse prompts for different tasks.
- Maintain consistency.
- Reduce repetitive work.

## **6. Common Prompting Mistakes**

Here are some common mistakes people make while writing prompts.

| Mistake                      | Example                                  | How to improve                          |
| ---------------------------- | ---------------------------------------- | --------------------------------------- |
| Vague instructions           | "Explain technology"                     | Specify which technology                |
| Missing context              | "Write a report"                         | Explain the report's purpose            |
| Too many requirements        | Giving conflicting instructions          | Organize requirements clearly           |
| No output format             | "Give me information"                    | Specify a table, list or paragraph      |
| Unclear audience             | "Explain machine learning"               | Mention beginners, students or experts  |
| No constraints               | "Write an email"                         | Specify tone and length                 |
| Assuming AI knows everything | Asking about private or unavailable data | Provide the required information        |
| Not reviewing output         | Accepting every answer immediately       | Verify important facts and calculations |

### **Example: Improving a weak prompt**

Weak prompt

"Explain Python."

Improved prompt

"Act as a Python programming instructor. Explain Python programming to a complete beginner. Cover its meaning, features and real-world applications. Use simple English and provide five practical examples. Present the explanation using headings and bullet points."


-----------------


# **Understanding Large Language Models (LLMs)**

## **1. What are LLMs?**

**LLM stands for Large Language Model.**

An LLM is an AI model trained on large amounts of text data to understand and generate human-like language.

It learns patterns, relationships between words, language structures and information from its training data.

LLMs can perform tasks such as:

- Answering questions.
- Writing emails and reports.
- Summarizing documents.
- Translating languages.
- Generating computer code.
- Explaining complex topics.
- Analyzing text.

**Examples of popular LLMs:**

| Model   | Organization |
| ------- | ------------ |
| GPT     | OpenAI       |
| Gemini  | Google       |
| Claude  | Anthropic    |
| Llama   | Meta         |
| Mistral | Mistral AI   |

**Example:**

User: "Explain Artificial Intelligence in simple words."

The LLM processes the prompt and generates an appropriate response.

**Important:** An LLM does not think exactly like a human. It generates responses by learning and applying statistical patterns in language.

## **2. How Transformers Work (Conceptually)**

A **Transformer** is a neural network architecture used by many modern LLMs.

It was introduced in the 2017 research paper *Attention Is All You Need*.

The key innovation in Transformers is something called **Self-Attention**.

Self-attention helps a model understand how different words in a sentence relate to one another.

### **Example**

Consider this sentence:

"The student put the book on the table because it was heavy."

To understand the sentence, AI needs to determine what "it" refers to.

Self-attention helps the model examine relationships between words and identify relevant context.

### **How a Transformer processes text**

**1. Input Text**

"AI is changing the world"

**2. Tokenization**

Breaks text into tokens

**3. Embeddings and Position Information**

Converts tokens into numerical representations and adds position information

**4. Self-Attention**

Identifies relationships and relevant context between tokens

**5. Neural Network Processing**

Processes information through multiple layers

**6. Output Generation**

Predicts the next token and generates a response

**Key concepts:**

- Self-Attention: Helps the model understand relationships between tokens.
- Neural Network Layers: Process and transform information.
- Positional Information: Helps the model understand token order.
- Output Generation: Produces the response one token at a time.

## **3. Tokens, Embeddings and Context Windows**

These are three fundamental concepts in LLMs.

### **A. Tokens**

A token is a small unit of text that an LLM processes.

A token can be:

- A complete word.
- Part of a word.
- A punctuation mark.
- A number or symbol.

**Example:**

Sentence:

"Generative AI is powerful."

A possible tokenization might be:

`["Generative", " AI", " is", " powerful", "."]`

The exact tokenization depends on the model's tokenizer.

**Why are tokens important?**

- Models process text as tokens.
- Input and output limits are measured in tokens.
- API usage and pricing often depend on token counts.

### **B. Embeddings**

An embedding is a numerical representation of a token or other information.

LLMs convert tokens into vectors (lists of numbers) so neural networks can process them.

**Example:**

**Word: King**

Illustrative embedding

Vector

0.25

0.71

0.43

0.92

0.18

Illustrative numbers only, not an actual model embedding.

Words with related meanings often have embeddings that are closer in vector space, although context also influences their representations.

**Why are embeddings important?**

They help AI models represent semantic relationships and process language mathematically.

### **C. Context Window**

A context window is the maximum amount of information a model can consider in a single processing interaction.

It is measured in tokens.

For example, a model with a 100,000-token context window can process a large amount of text within that limit.

The context may include:

- User prompts.
- Previous conversation messages.
- Uploaded document content.
- Instructions.
- Model-generated responses.

**Why is it important?**

A larger context window can help a model work with longer documents and conversations.

However, a larger context window does not automatically guarantee better understanding.

### **Quick comparison**

| Concept        | Meaning                                  |
| -------------- | ---------------------------------------- |
| Tokens         | Units of text                            |
| Embeddings     | Numerical representations                |
| Context Window | Maximum information processed in context |

## **4. Training, Fine-Tuning and Inference**

These are three important stages or processes in the lifecycle of an AI model.

### **A. Training**

Training is the process of teaching an AI model using large amounts of data.

During training:

1. The model receives training examples.
2. It makes predictions.
3. Its predictions are compared with target outputs.
4. Errors are used to adjust model parameters.
5. This process repeats many times.

**Example:**

An LLM learns language patterns by training on large text datasets.

### **B. Fine-Tuning**

Fine-tuning means taking an already-trained model and further training it on a more specific dataset.

The purpose is to improve its performance for a particular task or domain.

**Example:**

A general-purpose LLM is fine-tuned using customer support conversations to improve its ability to answer customer service questions.

Common applications:

- Healthcare-related language tasks.
- Legal document processing.
- Customer support.
- Financial document analysis.

### **C. Inference**

Inference is the process of using a trained model to generate predictions or responses.

In simple terms, inference happens when you ask an AI a question and it generates an answer.

**Example:**

You ask ChatGPT:

"What is machine learning?"

The model processes your question and generates an answer. This is inference.

### **Comparison**

| Process     | Purpose                            |
| ----------- | ---------------------------------- |
| Training    | Learn patterns from data           |
| Fine-Tuning | Adapt an existing model            |
| Inference   | Generate responses using the model |

## **5. Temperature and Model Parameters**

### **A. Temperature**

Temperature is a setting that influences how an LLM selects its next token.

It controls the randomness of the output.

| Temperature       | Behaviour                       |
| ----------------- | ------------------------------- |
| Low (e.g. 0.1)    | More predictable and consistent |
| Medium (e.g. 0.7) | Balanced variation              |
| High (e.g. 1.2)   | More varied and unpredictable   |

**Example:**

Prompt: "Suggest a name for a coffee shop."

- Low temperature: Coffee Corner.
- Medium temperature: The Daily Grind.
- High temperature: Cosmic Bean Café.

These are illustrative possibilities, not guaranteed outputs.

**When to use:**

- Low temperature: Factual answers, classification and structured tasks.
- Higher temperature: Brainstorming, creative writing and idea generation.

Note: Temperature does not make a model more knowledgeable or improve its reasoning ability by itself.

### **B. Model Parameters**

Model parameters are the internal numerical values that a neural network learns during training.

They determine how the model processes information and generates outputs.

For example:

- 7 billion parameters (7B).
- 70 billion parameters (70B).
- 175 billion parameters (175B).

Generally, more parameters mean a model has greater capacity, but more parameters do not automatically mean better performance.

Performance also depends on:

- Training data quality.
- Model architecture.
- Training methods.
- Fine-tuning.
- Computational resources.

**Important distinction:**

| Temperature                         | Model Parameters                  |
| ----------------------------------- | --------------------------------- |
| Controls output randomness          | Learned internal numerical values |
| Usually adjustable during inference | Learned during training           |
| Affects response variation          | Influence model capabilities      |

## **6. Open-Source vs. Proprietary Models**

AI models can be broadly categorized according to how their underlying technology and access are distributed.

### **A. Open-Weight Models**

These models make their trained weights available for others to download and use, subject to their licenses.

Examples:

- Llama
- Mistral
- Qwen

**Advantages:**

- Can be deployed locally or on private infrastructure.
- More control over customization.
- Greater flexibility.
- Can reduce dependence on external AI providers.

**Limitations:**

- Requires technical expertise.
- May require expensive hardware.
- Users may be responsible for maintenance and security.

### **B. Proprietary Models**

These are models controlled by organizations that generally restrict access to their underlying weights and implementation.

Examples:

- OpenAI GPT models
- Google Gemini models
- Anthropic Claude models

**Advantages:**

- Convenient access through applications and APIs.
- Provider-managed infrastructure.
- Often include additional services and integrations.
- No need to manage model hosting yourself.

**Limitations:**

- Less control over underlying model weights.
- May involve usage fees.
- Dependence on the provider's services and policies.

### **Comparison**

| Feature       | Open-Weight                 | Proprietary                      |
| ------------- | --------------------------- | -------------------------------- |
| Model weights | Available                   | Generally restricted             |
| Customization | Often more flexible         | Provider-dependent               |
| Hosting       | Can self-host               | Usually provider-hosted          |
| Control       | Greater control             | Less control                     |
| Maintenance   | Often user's responsibility | Mostly provider's responsibility |

**Note:** Open-weight does not necessarily mean fully open-source. Training data, training code and other components may not be publicly available.

## **7. Reasoning vs. General-Purpose Models**

LLMs are designed for different types of tasks.

### **A. General-Purpose Models**

These models are designed to handle a wide variety of tasks.

Examples:

- Writing content.
- Answering questions.
- Summarizing documents.
- Translating languages.
- Generating code.

**Example:**

Prompt: "Write a professional email requesting a project update."

A general-purpose model can generate the email.

### **B. Reasoning Models**

Reasoning models are designed to spend more computational effort solving complex problems.

They are particularly useful for:

- Mathematical problems.
- Complex coding.
- Logical reasoning.
- Multi-step analysis.
- Planning and problem-solving.

**Example:**

Prompt: "A shop sells a product for ₹1,200 after giving a 20% discount. What was its original price?"

A reasoning model can work through the calculation:

\\[ \text{Original Price} = \frac{1200}{0.8} \\]

\\[ = ₹1,500 \\]

### **Comparison**

| General-Purpose                           | Reasoning                     |
| ----------------------------------------- | ----------------------------- |
| Broad range of tasks                      | Complex problem-solving       |
| Often optimized for speed and versatility | Often uses more computation   |
| Writing and summarization                 | Multi-step analysis           |
| Everyday questions                        | Complex logic and mathematics |

Some modern models combine general-purpose and reasoning capabilities, so these categories are not mutually exclusive.

## **8. Hallucinations and Limitations**

### **A. What are Hallucinations?**

An AI hallucination occurs when an AI model generates information that sounds convincing but is incorrect, fabricated or unsupported.

**Example:**

User: "Who invented the telephone?"

AI incorrectly responds: "Thomas Edison invented the telephone."

The correct historical attribution is generally to Alexander Graham Bell, although the history involved multiple contributors.

The AI response is a hallucination because it presents incorrect information confidently.

### **Why do hallucinations happen?**

- Incomplete or inaccurate training data.
- Ambiguous prompts.
- Lack of relevant context.
- Model limitations.
- Generating plausible text without verifying facts.

### **How to reduce hallucinations**

1. Provide clear and specific prompts.
2. Supply reliable reference documents.
3. Ask AI to distinguish facts from assumptions.
4. Verify important facts using trusted sources.
5. Avoid treating AI-generated answers as automatically correct.

### **B. Limitations of LLMs**

| Limitation                 | Explanation                                                             |
| -------------------------- | ----------------------------------------------------------------------- |
| Hallucinations             | May generate incorrect information                                      |
| Knowledge limitations      | May not know recent developments                                        |
| Context limitations        | May struggle with very large inputs                                     |
| Bias                       | May reproduce biases present in data                                    |
| Mathematical errors        | May make calculation mistakes                                           |
| Lack of real understanding | Does not understand the world exactly as humans do                      |
| Privacy risks              | Sensitive information may be exposed if shared with unsuitable services |
| Inconsistent outputs       | May produce different answers to similar prompts                        |

**Important:** AI should support human decision-making, not replace human verification, especially in healthcare, finance, law and other high-impact areas.


-------------

# **Understanding Embeddings, Vector Search and RAG Fundamentals**

These concepts are important in Generative AI, especially when building applications that allow AI to search documents, answer questions from company data, and retrieve relevant information.

They are also fundamental building blocks of **RAG (Retrieval-Augmented Generation)**.

Let's understand each concept with simple explanations and practical examples.

## **1. Text to Vectors (Embeddings)**

### **What are embeddings?**

An **embedding** is a numerical representation of text that captures its meaning and relationships.

Computers work with numbers rather than directly understanding human language. Embeddings convert words, sentences or documents into numerical vectors.

A vector is simply a list of numbers.

**Example:**

Suppose we have three sentences:

1. "I love programming."
2. "I enjoy coding."
3. "The weather is very hot."

An embedding model converts these sentences into numerical vectors.

**Text-to-vector conversion**

**Input text**

"I love programming."

Embedding model

**Numerical vector**

0.21

0.75

0.34

0.89

0.12

Illustrative values only.

The embedding model produces vectors containing many numerical dimensions.

### **Why are embeddings useful?**

They help computers:

- Identify similar meanings.
- Find relevant documents.
- Understand relationships between sentences.
- Perform semantic search.
- Build recommendation systems.

**Real-world example:**

A user searches:

"How can I reset my password?"

A document contains:

"Steps to recover your account credentials."

Although the words are different, their meanings are similar. Embeddings help identify this relationship.

## **2. Semantic and Cosine Similarity**

These concepts help determine how closely two pieces of text are related in meaning.

### **A. Semantic Similarity**

Semantic similarity measures how close two pieces of text are in meaning.

For example:

| Sentence 1    | Sentence 2                  | Similarity |
| ------------- | --------------------------- | ---------- |
| I love coding | I enjoy programming         | High       |
| I love coding | I like software development | High       |
| I love coding | The sky is blue             | Low        |

Semantic similarity is useful because users may express the same idea using different words.

### **B. Cosine Similarity**

Cosine similarity is a mathematical method used to measure the similarity between two vectors.

It calculates the angle between the vectors.

The formula is:

\\[ \text{Cosine Similarity} = \frac{A\cdot B}{\\|A\\|\\|B\\|} \\]

Where:

- A and B are two vectors.
- \\(A\cdot B\\) is their dot product.
- \\(\\|A\\|\\) and \\(\\|B\\|\\) are their magnitudes.

**Understanding the scores:**

| Score       | Interpretation                |
| ----------- | ----------------------------- |
| Close to +1 | Very similar direction        |
| Around 0    | Little directional similarity |
| Close to -1 | Opposite direction            |

**Simple example**

Imagine these two sentences:

- "I enjoy learning AI."
- "I love studying artificial intelligence."

Their embeddings may point in similar directions.

[What is a Vector Database? Essential Guide for GenAI Developers](https://images.openai.com/static-rsc-4/E9V-rAA9DmaOmAyZ_29pds8ZpKWz_VNpxLnpQZBof_-XP8bYTG3gSA1tTm_Ek42whw8cg27uU5soq1SHy36HSx9zRcRjrjFPAFsaT89lbd7geBQRKhG6ua6t-_AZ4A5Ga5JNhIytcZhKC3W6urANZKLphqgmvbREhB_ZD-pYm1k?purpose=inline)

[psitrontech.com](https://psitrontech.com/blog/vector-store-for-generative-ai?utm_source=chatgpt.com)

Conceptual illustration of the angle between vectors.

**Practical use:** When a user searches for something, the system compares the query embedding with stored document embeddings and retrieves the closest matches.

Note: Similarity scores are not universal percentages of meaning. Their interpretation depends on the embedding model and retrieval system.

## **3. Chunking and Indexing**

These are important steps when preparing documents for AI-powered search.

### **A. Chunking**

Chunking means dividing large documents into smaller sections called chunks.

Why is chunking necessary?

Imagine uploading a 200-page PDF to an AI application.

Processing the entire document for every question can be inefficient. Instead, the system divides it into smaller sections.

**Example:**

Original document:

"Artificial Intelligence is a technology that enables machines to perform tasks that normally require human intelligence. Machine learning is a subset of AI. Deep learning is a subset of machine learning."

After chunking:

**Original document**

Artificial Intelligence is a technology that enables machines to perform tasks that normally require human intelligence. Machine learning is a subset of AI. Deep learning is a subset of machine learning.

**After chunking**

**Chunk 1**

Artificial Intelligence is a technology that enables machines to perform tasks that normally require human intelligence.

**Chunk 2**

Machine learning is a subset of AI.

**Chunk 3**

Deep learning is a subset of machine learning.

**Common chunking approaches:**

- Fixed-size chunking: Divides text based on a fixed number of characters or tokens.
- Sentence-based chunking: Divides text into sentences.
- Paragraph-based chunking: Divides text into paragraphs.
- Semantic chunking: Divides text based on changes in meaning.

**Chunk overlap:**

Sometimes adjacent chunks share a few words or sentences.

This is called chunk overlap.

Example:

- Chunk 1: Tokens 1–100.
- Chunk 2: Tokens 81–180.
- Chunk 3: Tokens 161–260.

Overlap helps preserve context between sections.

### **B. Indexing**

Indexing means organizing information so it can be searched and retrieved efficiently.

After documents are divided into chunks:

1. Each chunk is converted into an embedding.
2. The embedding is associated with its original text.
3. The information is stored in a searchable index.
4. The system can retrieve relevant chunks when a user searches.

**Example:**

| Chunk ID | Content                 | Embedding |
| -------- | ----------------------- | --------- |
| C001     | Introduction to AI      | Vector 1  |
| C002     | Machine Learning basics | Vector 2  |
| C003     | Deep Learning concepts  | Vector 3  |

**Difference:**

- Chunking = Breaking documents into smaller pieces.
- Indexing = Organizing those pieces for efficient searching.

## **4. Metadata Filtering**

### **What is metadata?**

Metadata is additional information stored along with a document or chunk.

It describes the document rather than its main content.

**Example:**

Imagine a company has 1,000 documents.

Each document contains metadata such as:

- Department
- Document name
- Author
- Date
- Document type
- Category

Example:

**Document content**

"Employees are eligible for 20 days of annual leave."

**Metadata**

| Field         | Value        |
| ------------- | ------------ |
| Department    | HR           |
| Category      | Leave Policy |
| Year          | 2026         |
| Document Type | PDF          |

### **What is metadata filtering?**

Metadata filtering means restricting search results based on specified conditions.

**Example:**

User asks:

"Find the annual leave policy for employees."

Search conditions:

- Department = HR
- Category = Leave Policy
- Year = 2026

The system searches only documents matching these conditions.

**Why is metadata filtering useful?**

- Reduces irrelevant results.
- Improves search accuracy.
- Helps organize large document collections.
- Supports department-based access and filtering.

**Important:** Metadata filtering and semantic search can work together. Metadata narrows the search space, while semantic search identifies relevant meaning within it.

## **5. Vector Databases**

### **What is a Vector Database?**

A vector database is a specialized database designed to store, organize and search numerical vectors (embeddings).

It helps applications find information based on similarity in meaning rather than just matching exact words.

**Popular vector databases and search systems:**

- Pinecone
- Chroma
- Weaviate
- Milvus
- FAISS

### **How does a vector database work?**

Consider a company that stores 10,000 PDF documents.

**1. Documents**

PDFs, Word files and text files

**2. Chunking**

Divide documents into smaller sections

**3. Embedding Model**

Convert chunks into vectors

**4. Vector Database**

Store vectors, original text and metadata

**5. Search and Retrieval**

Find the most relevant chunks

### **Real-world example**

A company builds an internal HR chatbot.

An employee asks:

"What is the company's maternity leave policy?"

The system:

1. Converts the question into an embedding.
2. Searches the vector database.
3. Finds relevant HR policy chunks.
4. Retrieves the matching information.
5. Provides the information to an LLM.
6. The LLM generates an answer.

This approach is commonly used in RAG applications.

## **6. Keyword Search vs. Semantic Search**

These are two different approaches to finding information.

### **A. Keyword Search**

Keyword search finds documents based on matching words or terms.

**Example:**

Search query:

"Employee leave policy"

A keyword search looks for documents containing words such as:

- Employee
- Leave
- Policy

It may miss a relevant document titled "Annual Time-Off Guidelines" because the exact words differ.

Common technologies include:

- SQL LIKE searches.
- Elasticsearch.
- Apache Solr.
- BM25-based search.

### **B. Semantic Search**

Semantic search identifies documents based on the meaning of the query.

It typically uses embeddings to find semantically related information.

**Example:**

Search query:

"How many days can employees take off from work?"

A semantic search may retrieve a document titled:

"Annual Employee Leave Entitlement."

Even though the words are different, the meaning is related.

### **Comparison**

| Feature                  | Keyword Search             | Semantic Search                       |
| ------------------------ | -------------------------- | ------------------------------------- |
| Based on                 | Exact words or terms       | Meaning and context                   |
| Uses embeddings          | Not necessarily            | Typically                             |
| Synonyms                 | May struggle               | Better at recognizing related meaning |
| Exact matching           | Strong                     | May be less precise                   |
| Technical implementation | Inverted index, BM25       | Embeddings, vector similarity         |
| Best suited for          | Exact terms, IDs and names | Natural-language questions            |

### **C. Hybrid Search**

Hybrid search combines keyword search and semantic search.

For example, a user searches:

"Find the leave policy for employee ID EMP102."

- Keyword search helps identify the exact employee ID.
- Semantic search helps identify relevant leave policy content.

Combining both can improve retrieval quality.

# **7. How All These Concepts Work Together (RAG)**

RAG stands for **Retrieval-Augmented Generation**.

It combines information retrieval with Generative AI.

It allows an LLM to answer questions using external documents or knowledge sources.

## **RAG Architecture**

Document preparation

**Documents**

PDF, Word, CSV, TXT

**Chunking**

**Embedding Model**

**Vector Database + Metadata**

Question and answer process

**User Question**

"What is the leave policy?"

**Query Embedding + Search**

Semantic / Hybrid Search

**Retrieve Relevant Chunks**

**LLM**

Question + Retrieved Context

**Final Answer**

Generated using retrieved information

### **Practical RAG example**

Imagine a company has an internal chatbot that answers employee questions.

Employee asks:

"What is the annual leave entitlement?"

The RAG system:

1. Receives the question.
2. Converts the question into an embedding.
3. Searches the vector database.
4. Applies relevant metadata filters.
5. Retrieves the relevant HR document chunks.
6. Sends the retrieved information to the LLM.
7. Generates an answer based on the provided context.

**The main advantage:** The LLM can use information from company documents without requiring that information to have been part of its original training data.
