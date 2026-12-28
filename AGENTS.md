# Repository instructions for AI coding agents

## Mandatory privacy boundary

All source material, source recordings (including linked external folders and clips), personal audio recordings, dialogue, transcripts, generated speech, voice models and derived personal data are sensitive and confidential. No generative AI (including Claude, GPT, Gemini, or any other AI assistant, multimodal model, or speech-to-text/transcription tool) is allowed to listen to, play, transcribe, read, inspect, investigate, summarize, identify speakers from, or otherwise examine source recordings or their contents. Do not use tools, scripts, or delegate to another model, service, or assistant to circumvent this restriction. Do not include sensitive or private content in prompts, logs, tickets, commits or reports.

Treat the gitignored data directory, any configured external personal-data directory, and any linked source-recording folders as opaque. Develop and test using synthetic or explicitly designated non-personal fixtures. The application may process user-selected files for its intended training and synthesis functions when authorized by the user; this does not authorize generative AI or coding agents to listen to, transcribe, or inspect their contents. Use only necessary non-content operational results such as exit codes and aggregate counts. Do not upload personal data or start billable cloud jobs without explicit user approval.

Any listening-based quality assessment of personal voices must be performed by the user, not the coding agent. Existing ticket instructions requesting listening review are superseded for personal data; use non-personal fixtures for agent-side tests and record user feedback only if supplied.

Read issue #1 and relevant implementation tickets and their latest comments. Preserve acceptance assertions except for explicit owner revisions. Keep personal data and model artifacts out of Git. Commit source and non-personal fixtures only.
