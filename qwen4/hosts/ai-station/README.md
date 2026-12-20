# ai-station

Qwen4-35B-A3B for coding agents (opencode) and chat (open-webui) on one host, from a fresh Ubuntu to a checked
server. Everything it runs is in this folder or in this fork's `qwen4/`.

| | |
|---|---|
| Host | Ryzen 9 9950X, 64 GB DDR5, RTX 3090 24 GB (the model) + RTX 3060 12 GB (the vision tower, an embedding model and a reranker), Samsung 9100 PRO NVMe, Ubuntu 26.04, driver 620 |
| Server | this fork's `qwen4` image (HyperQwen's series + `patches/vision-device.patch`), built from the checkout |
| Front | llama-swap v249 on 127.0.0.1:8081 behind nginx on port 8082 (the UI from the home network only), model `Qwen4 35B-A3B 576K (Vision, MTP)` |
| Load it carries | 4 agents at 500k tokens + 6 sub-agents at 260k at once, every turn above 50 tok/s per agent (~100 median), first token ~20 s on a cached 500k context; screenshots read on the 3060 in ~1.3 s |
| Chats that left host memory | up to 500 GB of them on the NVMe (`DISK_KV=500`, `~/HyperQwen-externalized-vision/disk-kv`, emptied at every start): a 142k-token chat back in 1.0 s instead of 31, a 488k-token one in 2.4 s instead of 143 ([docs/long-contexts.md](../../docs/long-contexts.md)) |

Measured with the settings in `llama-swap.yaml`: [docs/serving.md](../../docs/serving.md#the-tower-on-a-second-card)
(the tower on a second card) and [docs/long-contexts.md](../../docs/long-contexts.md), with a 40 GiB pool
(`HOST_KV=40`) and the 3090 at 300 W; the file now gives the pool 42 GiB and the card 270 W. At
44 GiB the server took 51.3 GiB of the host's 59.3 and left 1.5 GiB available, with 4 GiB pushed to swap.
The load was measured on Ubuntu 24.04 with driver 595 and the checkpoint on a SATA SSD; the host now runs Ubuntu
26.04 with driver 620.73.04 on an NVMe SSD, checked with `check.py` (step 8) but not measured again.

| file | goes to |
|---|---|
| `llama-swap.yaml` | `~/llama-swap.yaml` |
| `nginx-llama-swap.conf` | `/etc/nginx/sites-available/llama-swap` |
| `llama-swap.service`, `nvidia-power-limit.service`, `activity-prune.service`, `activity-prune.timer` | `/etc/systemd/system/` |
| `opencode/AGENTS.md`, `opencode/opencode.json` | `~/.config/opencode/` on the machine that runs opencode |
| `check.py`, `check-screenshot.png`, `activity-prune.py` | run from here |
| `retrieval/` | the embedding and reranker image and models (step 4), run from here |

## 0. Before wiping the old system

What is not in this repository and is not downloaded again:

```bash
# open-webui's chats, users and settings (a Docker volume)
docker run --rm -v open-webui:/data -v "$PWD":/backup ubuntu tar czf /backup/open-webui.tgz -C /data .
# the WireGuard tunnel (wg0, 10.255.255.1): it holds private keys, keep the copy private
sudo cp -a /etc/wireguard ./wireguard-backup
```

Optional, to skip 44 GB of downloads: copy the `models/` directory of the old checkout (the checkpoint and its
`-vision` copy) to the new disk with `sudo cp -a`. The container wrote some of its files as root, the vision tower
readable by root only, and `-a` keeps the `-vision` directory's hard links when both directories go in one copy.

## 1. Driver

```bash
sudo apt update && sudo apt install -y nvidia-driver-620-open && sudo reboot
nvidia-smi        # both cards, driver 620.x
```

Ubuntu 26.04 recommends 620-open (`ubuntu-drivers devices`) and still has 595-open, the driver the load was measured
with.

## 2. Docker and the NVIDIA Container Toolkit

```bash
sudo apt install -y ca-certificates curl git
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" |
  sudo tee /etc/apt/sources.list.d/docker.list
sudo apt update && sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker "$USER"         # then log out and in

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey |
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' |
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt update && sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
docker run --rm --gpus all nvidia/cuda:13.0.3-base-ubuntu24.04 nvidia-smi     # both cards
```

Installed on Ubuntu 26.04 (Docker's repository has `resolute`): Docker CE 29.10.2, compose 5.8.1 and the toolkit
1.20.3.

## 3. The fork and its image

```bash
git clone https://github.com/Elli610/HyperQwen-externalized-vision ~/HyperQwen-externalized-vision
cd ~/HyperQwen-externalized-vision/qwen4
docker compose build
```

The build installs the vLLM wheel, applies the series with `patches/vision-device.patch` and runs the track's CPU
tests (a 17 GB image). Compose never pulls this image: `qwen4/docker-compose.yml` names it
`hyperqwen-qwen4-externalized-vision:local` with `pull_policy: build`, so every `up` builds it from the checkout,
from the cache when nothing changed (2 s). Build it here, before llama-swap starts it: llama-swap waits 900 s for
the server and the first build took 19 minutes here.

## 4. The checkpoint and the vision tower

```bash
cd ~/HyperQwen-externalized-vision/qwen4
docker compose run --rm qwen4 prepare      # 43 GB into ~/HyperQwen-externalized-vision/models
docker compose run --rm qwen4 venv/bin/python qwen4/scripts/add_vision.py /models/Qwen4-35B-A3B-HyperQwen
```

`add_vision.py` fetches the 0.9 GB bf16 tower, checks its sha256 and writes `models/Qwen4-35B-A3B-HyperQwen-vision`
(the other files hard-linked), which `llama-swap.yaml` serves; about 20 s. With the models copied in step 0,
`prepare` finds the checkpoint and returns at once, and `add_vision.py` is not needed: it stops on the `-vision`
directory that exists.

### The embedding model and the reranker (RTX 3060)

Qwen3-Embedding-4B and Qwen3-Reranker-4B, both Q6_K, served by llama.cpp's `llama-server` next to the vision
tower (`retrieval/`):

```bash
cd ~/HyperQwen-externalized-vision/qwen4/hosts/ai-station/retrieval
docker build --target server  -t llama-cpp-retrieval:local   .     # llama.cpp v1.1.1, by commit; 6.5 min
docker build --target convert -t llama-cpp-retrieval:convert .
./prepare.sh
```

`prepare.sh` downloads Qwen's own `Qwen3-Embedding-4B-Q6_K.gguf` and `Qwen/Qwen3-Reranker-4B` at pinned commits,
every file checked against the Hub's hash (11.3 GB, ~4 min), converts the reranker with the image's llama.cpp
(rank pooling and the `yes`/`no` labels, checked in the file's metadata) and quantizes it (~6 min). The image's
compile and the conversion run without a network. On a host already serving, `--build-arg JOBS=6` and
`LIMITS="--cpus 4 --device-read-bps /dev/sda:80mb --device-write-bps /dev/sda:60mb"` keep them from slowing it:
at full speed, writes to the SATA SSD Qwen4 reads its n-gram table from dropped it to ~10 tok/s for a minute.
The NVMe that replaced it is `/dev/nvme0n1`.

In `llama-swap.yaml` each runs in its own container on the 3060 (`CUDA_DEVICE_ORDER=PCI_BUS_ID`,
`CUDA_VISIBLE_DEVICES=1`), reachable on 127.0.0.1 only, as an unprivileged user with a read-only file system, no
capabilities and the models read-only; one persistent group keeps them and Qwen4 loaded together. Measured:

| | |
|---|---|
| 3060 memory | 9.5 GB of 12 with all three loaded (tower 1.4, each llama-server 4.0), 9.8 GB at peak |
| a screenshot (Qwen4) | 1.28 s with the retrieval models idle, 2.96 s while both run 4 requests at a time without pause |
| the retrieval models then | 1.5 embeddings (of ~700 tokens) and 1.5 reranked documents a second, the 3060 99% busy |
| an input | up to 1024 tokens: `-c 4096 -np 4` gives each of the 4 slots 1024 (a query with its document and the reranker's template, ~70 tokens, counts as one input) |

Requests go to `/v1/embeddings` (model `qwen3-embedding-4b`) and `/v1/rerank` (model `qwen3-reranker-4b`) with
`Content-Type: application/json`: llama-swap reads the model from a body of another type as a form, and finds
none (curl's `-d` sends one unless `-H 'Content-Type: application/json'` is given).

## 5. The 3090 at 270 W

```bash
cd ~/HyperQwen-externalized-vision/qwen4/hosts/ai-station
nvidia-smi --query-gpu=index,name,uuid --format=csv   # the 3090's UUID must be the one in the unit
sudo cp nvidia-power-limit.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now nvidia-power-limit
nvidia-smi --query-gpu=index,name,power.limit --format=csv
```

270 W is the cap HyperQwen's own figures are measured at ([docs/results.md](../../docs/results.md)). On this host
300 W cost nothing measurable against 350 W, and 250 W cost 10-20% once the card was saturated.

## 6. llama-swap

```bash
cd /tmp
curl -fLO https://github.com/mostlygeek/llama-swap/releases/download/v249/llama-swap_249_linux_amd64.tar.gz
curl -fLO https://github.com/mostlygeek/llama-swap/releases/download/v249/llama-swap_249_checksums.txt
sha256sum --check --ignore-missing llama-swap_249_checksums.txt
tar xzf llama-swap_249_linux_amd64.tar.gz llama-swap && sudo install -m 755 llama-swap /usr/local/bin/llama-swap

cd ~/HyperQwen-externalized-vision/qwen4/hosts/ai-station
cp llama-swap.yaml ~/llama-swap.yaml
mkdir -p ~/llama-swap
sudo cp llama-swap.service activity-prune.service activity-prune.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now llama-swap activity-prune.timer
```

The paths in `llama-swap.yaml` and the user in `llama-swap.service` assume the user `elli` and the clone in
`~/HyperQwen-externalized-vision`. The model loads on the first request (about 3 minutes) and stays loaded.

The Activity page's requests are kept in `~/llama-swap/activity.sqlite` (`store` in `llama-swap.yaml`), across
restarts and without llama-swap's in-memory limit of 1000. A request is one row of numbers (tokens, speeds, status;
no prompt or answer), about 350 bytes. llama-swap never prunes that file: every hour `activity-prune.timer` moves
the requests older than 30 days to `~/llama-swap/archive/activity-YYYY-MM.jsonl.zst` (one JSON line a request, zstd
level 19), so the Activity page shows the last month, and deletes the oldest requests if the store still passes
200 GB. An archived month reads back with `zstd -dc ~/llama-swap/archive/activity-2026-12.jsonl.zst`.

What llama-swap shows: its Activity page and `/api/metrics/activity` have each request's input, output and cached
tokens, prompt speed and tokens/s (the server puts usage and per-request timings in every response, streamed or
not); vLLM's Prometheus metrics are at
`http://<host>:8082/upstream/Qwen4%2035B-A3B%20576K%20(Vision,%20MTP)/metrics`. llama-swap listens on
127.0.0.1:8081 only (`llama-swap.service`): port 8082 is nginx's (step 7).

## 7. nginx, WireGuard and the firewall

nginx serves llama-swap on port 8082 (`nginx-llama-swap.conf`). The model API (`/v1/`) answers whoever the firewall
lets in; the rest (`/ui`, `/api/`, `/upstream/`, `/logs`) answers the home network (192.168.1.0/24), 10.0.1.1 (one
WireGuard peer) and the host itself, and gives everyone else a 403. ufw lets SSH in from the home network only, ports
8082 (nginx) and 8080 (open-webui) from the home network and the tunnel, and the tunnel's UDP port from anywhere.

```bash
sudo apt install -y nginx ufw wireguard-tools
cd ~/HyperQwen-externalized-vision/qwen4/hosts/ai-station
sudo cp nginx-llama-swap.conf /etc/nginx/sites-available/llama-swap
sudo ln -sf /etc/nginx/sites-available/llama-swap /etc/nginx/sites-enabled/llama-swap
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl reload nginx
```

The tunnel: step 0's `wg0.conf` (`Address = 10.255.255.1/24`, `ListenPort = 51821`, one `[Peer]` a client, the peers
at 10.0.1.x). It holds the host's private key: root only.

```bash
sudo install -d -m 700 /etc/wireguard
sudo install -m 600 wireguard-backup/wg0.conf /etc/wireguard/wg0.conf
sudo systemctl enable --now wg-quick@wg0
sudo wg show wg0
```

The tunnel reaches this host only: `wg0.conf` has no `PostUp` NAT, and ufw drops forwarded traffic. Peers outside the
house need the router to forward UDP 51821 to the host.

The firewall, from a machine on the home network (enabled from the tunnel or from outside, it cuts the SSH session):

```bash
sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow from 192.168.1.0/24 to any port 22 proto tcp comment "ssh: home network"
sudo ufw allow from 192.168.1.0/24 to any port 8082 proto tcp comment "llama-swap: home network"
sudo ufw allow in on wg0 to any port 8082 proto tcp comment "llama-swap: wireguard"
sudo ufw allow from 192.168.1.0/24 to any port 8080 proto tcp comment "open-webui: home network"
sudo ufw allow in on wg0 to any port 8080 proto tcp comment "open-webui: wireguard"
sudo ufw allow 51821/udp comment "wireguard"
sudo ufw --force enable
sudo ufw status numbered
```

Docker's own iptables rules open nothing past ufw: vLLM (`BIND`, 127.0.0.1 by default) and the retrieval containers
publish on 127.0.0.1 only, and open-webui runs on the host's network, where ufw's rules apply. The rules allow the
home network over IPv4 only; nothing answers on the host's IPv6 address but the tunnel's port. Checked from an address
outside the home network: `/v1/models` goes through, `/ui/` and `/api/metrics/activity` get a 403.

## 8. Check

```bash
python3 ~/HyperQwen-externalized-vision/qwen4/hosts/ai-station/check.py
```

It loads the models if needed, then checks text, usage and timings in a streamed answer, the prefix cache, the
screenshot (read on the 3060), llama-swap's Activity data, vLLM's metrics, an embedding and a reranking; one line
each, exit status 1 if one fails. `nvidia-smi` then shows the 3090 at about 23 GB and the 3060 at about 9.5 GB.

## 9. opencode

On the machine that runs opencode: `opencode/AGENTS.md` to `~/.config/opencode/AGENTS.md` (every session then
checks its work: build, tests, type-check, format, lint), and the provider in `opencode/opencode.json` into
`~/.config/opencode/opencode.json` (opencode's `providers` format; older releases name it `provider`, with `npm`
and `options`). Its `baseURL` is the host on the LAN; over the WireGuard tunnel it is
`http://10.255.255.1:8082/v1`. `limit.context` is the server's request limit (589,824 tokens). The `nothink` variant
(`ai-station/Qwen4 35B-A3B 576K (Vision, MTP)#nothink`) answers without thinking, for compaction or titles.

## 10. open-webui (optional)

```bash
docker volume create open-webui
docker run --rm -v open-webui:/data -v "$PWD":/backup ubuntu tar xzf /backup/open-webui.tgz -C /data   # step 0's copy
docker run -d --name open-webui --network host --restart always -v open-webui:/app/backend/data \
  -e OPENAI_API_BASE_URLS=http://127.0.0.1:8082/v1 -e OPENAI_API_KEYS=dummy ghcr.io/open-webui/open-webui:main
```

Port 8080, from the home network and the tunnel (step 7). Without step 0's copy it starts empty: the first account
made is the admin.

## Updating

```bash
cd ~/HyperQwen-externalized-vision && git pull
cd qwen4 && docker compose build && sudo systemctl restart llama-swap
```

Build before the restart, for the same 900 s as in step 3.
