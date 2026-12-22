# pi-agent sandbox images

Build the pinned images from the repository root:

```sh
docker build -f deploy/agent-sandbox/Dockerfile.agent -t review-bot-pi-agent:0.73.1 .
docker build -f deploy/agent-sandbox/Dockerfile.proxy -t "$(review-bot agent-proxy-image)" deploy/agent-sandbox
```

The agent image installs from the committed `pi-agent/package-lock.json` via
`npm ci --ignore-scripts`; regenerate it with `npm install --package-lock-only --ignore-scripts` in that directory.

The worker supplies the selected OpenRouter or OpenCode Go key only to the
proxy container. The agent receives a dummy provider key and can reach only the
per-run internal network.
