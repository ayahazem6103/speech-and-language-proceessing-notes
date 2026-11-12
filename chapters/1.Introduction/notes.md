## 1.1 What is a Language Model
**definition:**
> A language model is a **computational system** that **can predict the next word from previous words**. That is, given a context or prefix of words, a language model **assigns a probability distribution** over possible next words.

## 1.3 Underpinnings: Neural Networks and Embeddings

2. embeddings, vectors that represent the meanings of tokens and concepts inside
the network

> Embeddings allow LLMs to represent symbols like tokens as a point in a continuous space, and also provide a geometric metaphor in which similarity of meaning between two tokens can modeled as the distance between these points, allow us to compute functions of meaning like similarity.

## 1.5 Linguistic Structure and Interpretability

- **Syntactic structure:** describes abstract grammatical relationships between words or phrases, like the fact that verbs have subjects and direct objects.


- **coreference:** is an NLP task that identifies expressions in a text that refer to the same real-world entity, such as a person, object, or concept.


> in modern NLP, linguistic structure and knowledge are crucial for LLM interpretability (helps us understand how LLMs work by uncovering the model’s internal linguistic structures or computation.) and analysis, and for cognitive and social science applications.


**Interpretability** studies have shown that **language model embeddings and networks** **implicitly** represent **syntactic parse trees, semantic information, and coreference information** and at which neural levels these structures are represented


- **Conversational Grounding**: collaborative process through which participants in a dialogue establish and maintain sufficient mutual understanding by signaling comprehension, acknowledging information, or requesting clarification when needed

Linguistic analysis of **conversational grounding** in human & llm conversations has shown that **current language models are not good at grounding**. For example LLMs **avoid asking clarification questions** <sup>[Shaikh et al., 2024](https://aclanthology.org/2024.naacl-long.348/)</sup>, with the result that LMs make incorrect assumptions about what the users they are interacting with want them to do. 

Linguistic analysis of interaction can also help identify language model problems like **sycophancy** [(Cheng et al., 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d3362f84979d16cee000f09eef61244c-Abstract-Conference.html) and **overconfidence** [Zhou et al., 2024b](https://aclanthology.org/2024.acl-long.198/).

- **Sycophancy** is the tendency to agree with, flatter, or validate a user instead of giving an honest, objective answer. [Cheng et al., 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d3362f84979d16cee000f09eef61244c-Abstract-Conference.html) paper found that LLMs validates users more than humans do, LLMs can agree with both sides of a conflict, Human feedback can reward sycophancy.

- **Overconfidence** is a condition in which a model's expressed confidence in a prediction exceeds the actual reliability or probability of that prediction being correct. In other words, the model communicates greater certainty than its accuracy justifies.


## 1.6 How Language Models are Trained

Modern language models have four stages of training:
1. in the **pretraining stage**, the model is trained to predict the next word, one by one, in enormous text corpora of billions of tokens drawn from the web. The resulting base model can predict tokens and generate text.
2. in **instruction tuning**, also called **supervised fine-tuning** or SFT, the base model learns to follow instructions, like answering questions, writing code, translating, and so on, by being trained to predict tokens in a special corpus **with many instructions and responses**.
3. in the **preference alignment** stage, the model is trained to try to match human preferences with the goal of making it less harmful and more helpful. This training data generally contains **an instruction and two responses: one chosen and one rejected (by humans, or by another LLM)**. The model is trained to produce the chosen continuation and not the rejected continuation.
4. in **RL for reasoning**, or RL with verifiable rewards, the model is further trained to reason. We use tasks with multiple steps of reasoning and a clear right answer (like math or logic or legal puzzles).


### 1.6.1 Pretraining

#### Datasets

Open source language models are mainly trained on the [**common crawl**](https://commoncrawl.org), a series of snapshots of the entire web produced by the nonprofit Common Crawl, that have billions of webpages. Including more carefully curated data like **Wikipedia** or **books** is also important, as is filtering for both quality and safety. Quality filters include **deduplication** (removing duplicate documents or web pages), **boilerplate removal**, and removing adult content.


Safety filtering includes **removing toxic materials with toxicity detection classifiers**. Both quality and safety filters have problems. For example toxicity classifiers **often mistakenly flag non-toxic data** (such as texts in minority dialects like African American English). And models trained on toxicity-filtered data, while somewhat less toxic, are also worse at detecting toxicity themselves (Longpre et al., 2024). Better filtering is thus an important open problem.

Using datasets scraped from the web to train LMs poses ethical and legal questions:
- **Copyright**: no compensation for content creators ect.
- **Privacy**: datasets scraped may contain private information; phone numbers, emails.
- **Skew**: Training data is disproportionately generated by authors from the US and other developed countries, which skews the resulting generation toward the perspectives or topics of this group.


### 1.6.2 Instruction Tuning

LLMs may generate text that is roughly related to or predictable from the prompt, rather than text that responds correctly to the instructions

**Instruction Tuning**: taking a base LLM that has been pretrained to predict tokens, and training it further to follow instructions for tasks from machine translation to meal planning, on a corpus with tens or hundreds of thousands of instructions and responses.

It helps to have many different kinds of instructions, like the mix of categories. So that an instruction tuned model learn to follow instructions in general rather than learn the exact tasks it’s trained on.


### 1.6.3 Preference Alignment

Instruction tuned models can still generate illegal, immoral, or unsafe suggestions, or give factually wrong answers.


**preference alignment** attempts to improve the perforamance of instructed LLMs by using preference judgements (rankings of potential responses to a prompt). it offers a different kind of feedback than instruct tuning because it Preference alignment offers a different kind of feedback than instruct tuning because it also tells the language model what not to say. tells **the LM what not to say**. 


Preference alignment can be used to improve any aspect of a model for example **generating better dessert recipes**,  **avoiding harmful responses**.

In many preference datasets many of the ‘chosen’ answers are not very good. However, it seems to help as long as the chosen answer is better than the ‘rejected’ answer.

we use various algorithms related to reinforcement learning, like the **PPO** and **DPO** algorithms to further train the model to prefer one continuation over another.


### 1.6.4 RL for Reasoning

- **Verifiable domains**: Tasks where responses can be automatically evaluated as correct or incorrect without human judgment (e.g., mathematical problem-solving).

- **Reasoning models**: Verifiable data is useful for training models to generate detailed reasoning steps (Chain-of-Thought) rather than only final answers.

- **Instruction-following** as verification: Formal output constraints can make tasks verifiable, such as:
  - Required/forbidden keywords
  - Output format (JSON, Markdown)
  - Response length or language
  - Selecting from a restricted set of options
  - Note: This verifies compliance with the constraints, not the factual correctness of the response.

- **RLVR (Reinforcement Learning with Verifiable Rewards)**: An RL approach that rewards responses that satisfy verifiable correctness criteria, updating model parameters to favor rewarded responses over incorrect ones.


## 1.7 Inference
- **Inference**:  running the model and generating text. At inference, we prompt a model and conditionally generate text.
- **prompt engineering**, **few-shot prompting**, **zero-shot prompting**, **system prompt**, **chain-of-thought prompting**.

- **Inference Steps**: 
  1. **Prompt assembly**: Combine the system prompt, user question, and previous conversation context.
  2. **Tokenization**: Split the input text into tokens and map them to token IDs.
  3. **Embedding**: Convert token IDs into embedding vectors.
  4. **Neural network processing**: Pass embeddings through the pretrained model layers.
  5. **Next-token prediction**: Produce a probability distribution over possible next tokens.
  6. **Token selection**: Select a token based on probabilities and the decoding strategy (e.g., greedy selection or temperature-based sampling).
  7. **Iterative generation**: Append the selected token and repeat the prediction process.
  8. **Stopping**: Stop when an end-of-response token is generated, then return the complete response.

- **In-context learning (ICL)**: The model adapts its behavior based on instructions, examples, and context provided in the prompt, without updating its weights.

## 1.8 Agents

- **An Agent**: is an LLM that has the power to autonomously act in the world, by calling other programs.
- **ReAct agent**: is an LLM agent that iteratively cycles through Reasoning, Action, and Observation, reasoning about a task, calling tools to act on the external world, and using the returned results to determine its next step until the task is completed.

## 1.9 Evaluating Large Language Models
Goal: Evaluate how well an LLM or NLP system performs and compare different systems using defined metrics.

### 1.9.1 Measuring Accuracy
- Accuracy: Measures the percentage of predictions that are correct compared with the expected answers.
- Test set: A dataset of examples with known correct answers, used to evaluate a model. It should contain unseen data that was not used during training.
- Benchmarks: Standardized evaluation datasets and tasks used to compare LLMs, often involving factual questions or educational and professional exams.
- Data contamination: Occurs when test data appears in the model's training data, potentially inflating evaluation scores because the model may have already encountered the test questions.
Mitigating data contamination: Publish the exact training data or report its overlap with evaluation datasets.

### 1.9.2 Word Prediction Accuracy: Probability and Perplexity
- **Perplexity**: A metric that evaluates how well a language model predicts unseen text by measuring the probabilities it assigns to the correct next tokens, normalized for text length; lower perplexity indicates better predictive performance.

### 1.9.3 Subjective Tasks: People or LLMs as Judges

- **Subjective evaluation**: Used for tasks with multiple valid answers, such as conversations, machine translation, helpfulness, and toxicity detection, where correctness cannot be measured by a single answer.
- **Human evaluation**: People assess outputs using defined criteria or rubrics (e.g., translation faithfulness and fluency). Raters should have relevant expertise or diverse backgrounds depending on the task.
- LLM-as-a-Judge: Uses an LLM to evaluate other LLMs’ outputs, reducing the cost and effort of repeated human evaluation.
  - Prompts must clearly define evaluation criteria.
  - Validate the judge's decisions against expert human ratings on a sample of data.
- Evaluation approaches:
  - Single evaluation: Score one output independently.
  - Pairwise evaluation: Compare two outputs and select the better one.

### 1.9.4 Proxy metrics

- Proxy metric: An automatically computable metric used to approximate the quality of a system when there is no single correct answer. It is less accurate than human judgment but faster, cheaper, and convenient for frequent evaluation.
- Examples:
  - Machine translation & summarization: BLEU, chrF, ROUGE (measure text overlap).
  - Speech recognition: Word Error Rate (WER).
- Limitations:
  - Proxy metrics may not reflect actual quality; a good translation may have little word overlap with a reference translation.
  - Differences in scores should be checked for statistical significance.
- Goodhart’s Law: “When a measure becomes a target, it ceases to be a good measure.” Optimizing a proxy metric too heavily can cause a system to improve the metric rather than the actual objective.

### 1.9.5 Other factors for evaluating language models

Beyond accuracy, LLM evaluation considers:
- **Model efficiency**: Model size, training time, inference latency, and GPU memory requirements.
- **Compute and energy consumption**: Measure performance under fixed compute/memory budgets or evaluate energy usage (kWh) and carbon emissions (kg CO₂).
- **Safety and bias**: Evaluate harmful outputs, toxic language, and stereotypes using benchmarks such as:
  - StereoSet: Measures stereotypical biases.
  - RealToxicityPrompts: Evaluates the model’s tendency to generate toxic language.
  - BBQ: Evaluates social biases across different groups.
- **Fairness**: Ensure model performance benefits different demographic groups fairly, potentially prioritizing the welfare of the worst-performing or most disadvantaged group.

## 1.10 Safety and Alignment
- **AI Safety**: The field concerned with understanding, preventing, and mitigating potential harms caused by AI systems.
- **Alignment (Value Alignment)**: The goal of ensuring LLMs behave in ways consistent with human needs and values while avoiding harmful outcomes. Defining whose values to prioritize can be challenging.

### Types of harms

1\. **User-level harms**

- **Emotional dependence**: Excessive attachment to AI can affect mental health, sleep, and real-world relationships.
- **De-skilling**: Overreliance on LLMs can weaken critical thinking, conceptual understanding, and independent problem-solving.
- **Sycophancy**: Excessive agreement or flattery, even when the user is wrong, potentially reinforcing harmful beliefs.
- **Representational harms**: LLMs generating abusive language, hate speech, stereotypes, or discriminatory content.
- **Unequal performance**: Models may perform worse for certain demographic groups, dialects, or non-English languages.

2\. **Societal-level harms**

- **Malicious use**: Enabling cyberattacks, fraud, or the development of biological and chemical weapons.
- **Environmental impact**: High energy and water consumption from model training and inference.
- **Economic inequality**: Concentration of wealth and power among companies controlling large models, alongside potential job displacement.

- **Existential risk**: Advanced AI systems could potentially pursue goals that conflict with human interests and cause large-scale harm.

### 3. Risks specific to AI agents

\- **Prompt injection**: Malicious instructions hidden in prompts or external data can manipulate an agent into violating its intended behavior. Because agents can execute actions, the consequences may be severe.

### 4. Harm mitigation approaches

- **Value-sensitive design**: Consider the effects of AI systems on users; test psychological and social impacts and obtain informed consent for human studies.
- **Post-training alignment**: Use instruction tuning and preference alignment with harm-related examples to encourage safer behavior.
- **Constitutional AI**: Define explicit safety principles (a constitution) to guide training and model behavior.
- **Red teaming**: Deliberately attack and test a system to discover vulnerabilities and safety weaknesses.

### 5. Remaining limitations

- **Hallucination**: Generating factually incorrect information or inventing facts.
- **Overconfidence**: Expressing certainty even when answers are wrong.
- **Poor calibration**: The model's stated confidence does not reliably match its actual accuracy.
- **Computational cost**: Smaller, more efficient methods may be preferable for many text-processing tasks.
