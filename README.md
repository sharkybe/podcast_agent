# podcast_agent

Turn a podcast into something you can ask questions about.

**[Try the live site](https://podcast-answers.onrender.com)** (the first visit can take about a minute while the server wakes up)

![How the podcast chat works: episodes become transcripts, chunks and a vector index; a question from the chat page goes through Retrieve, Augment and Generate and comes back as an answer with links to the episodes](docs/images/how-it-works.png)

## What it does

Listeners ask a question in a chat page and get a written answer based on what was said in the episodes, with links to the episodes it came from. It uses **RAG** (retrieval-augmented generation): before the AI answers, the backend looks up the most relevant passages and gives them to it to work from.

**Prepare the index** (top row, once for each new episode)

1. **Podcast episodes**: find the show and list its episodes from its public feed.
2. **Transcripts**: take each episode's text from Spotify, or transcribe the audio with an [ivrit.ai](https://www.ivrit.ai) Whisper model when Spotify has none.
3. **Chunks**: split each transcript into passages of about 400 tokens.
4. **Vector index**: save each chunk as numbers that capture its meaning (an embedding).

**Answer a question** (bottom row, every time someone asks)

1. **Frontend**: the listener types a question in the chat page.
2. **Retrieve**: the backend finds the passages that best match the question.
3. **Augment**: it puts the best 8 passages together with the question.
4. **Generate**: Gemini writes the answer, looking up more passages if it needs them, and the chat page shows it with links to the episodes.

**Read more**

- [Detailed architecture](docs/architecture.md): every step in depth, setup, commands and configuration
- [Experiments](docs/experiments/README.md): what was tested and what we learned

---

For more details, please contact me: **Shahar Ben Ezra**, [sharkybe@gmail.com](mailto:sharkybe@gmail.com)
