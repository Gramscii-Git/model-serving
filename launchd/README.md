# The launchd jobs that serve the models

These are the files that decide which model servers exist on a machine, on
which port, and with which flags. They were the only part of the stack that
lived nowhere but in `~/Library/LaunchAgents`: a rebuilt machine would come
back with every model downloadable and nothing to start it, and the one
line nobody would remember is `NARRATOR_URL` in the docling job, which is
what makes the second reader run at all.

They are copies, not the live files. Installing one:

    cp launchd/it.gramscii.models.<name>.plist ~/Library/LaunchAgents/
    launchctl bootstrap gui/$UID ~/Library/LaunchAgents/it.gramscii.models.<name>.plist

**After editing a plist, reload it rather than restarting the job.**
`launchctl kickstart -k` restarts with the configuration launchd already
holds, so an edited path silently keeps the old value:

    launchctl bootout   gui/$UID/it.gramscii.models.<name>
    launchctl bootstrap gui/$UID ~/Library/LaunchAgents/it.gramscii.models.<name>.plist

Confirm with `ps -p <pid> -o command=`, never with `/health`: an orphaned
server answers 200 and then times out on the first real call.

## What each one is

| job | port | what it serves |
|---|---|---|
| `docling` | 8005 | PDF extraction and chunking. `NARRATOR_URL` points it at the second reader, which transcribes the regions the layout model leaves as pictures |
| `dots-mocr` | 8016 | the local OCR, layout plus text |
| `embedder` | 8204 | EmbeddingGemma, PyTorch |
| `reranker` | 8006 | Qwen3-Reranker, PyTorch |
| `gemma-e4b-vision` | 8012 | the shared vision model |
| `qwen38-27b` | 8021 | on demand: `RunAtLoad` and `KeepAlive` are false on purpose, because it is 17 GB resident |

The paths inside are absolute and name this machine's home directory. A
different machine needs them rewritten, which is the point of reading them
here rather than guessing them.
