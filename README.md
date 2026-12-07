# ローカルLLM OpenAI互換プロキシ

FastAPIで動く、ローカル推論サーバーの起動管理つきOpenAI互換プロキシです。`llama.cpp` の `llama-server` で動かすGGUFモデルに加えて、`engines.toml` に起動コマンドを登録した外部エンジン（Maya / Strata / YASAKANI など）も同じ一覧・同じAPIで扱えます。Web UIからモデルを起動し、OpenAI API互換クライアントから `http://localhost:8000/v1/chat/completions` と `http://localhost:8000/v1/embeddings` を利用できます。Anthropic Messages API（`/v1/messages`）と OpenAI Responses API（`/v1/responses`）も転送します。

## セットアップ

```bash
cp .env.example .env
uv sync
```

必要に応じて `.env` を編集します。
GGUFモデルを使う場合は、`MODEL_DIR` と、少なくとも1つの利用可能な `LLAMA_BIN_DIR_CUDA`、`LLAMA_BIN_DIR_VULKAN`、`LLAMA_BIN_DIR_VULKAN_ROCMFPX`、`LLAMA_BIN_DIR_ROCM`、`LLAMA_BIN_DIR_ROCM_FASTMTP`、または互換設定の `LLAMA_BIN_DIR` が必要です。各パスには、llama.cppのビルドディレクトリ（例: `build-cuda`）またはその `bin` ディレクトリを指定できます。外部エンジンだけを使う場合は、これらを空欄にして `engines.toml` だけを用意できます（[外部エンジン](#外部エンジンenginestoml)）。

```env
LLAMA_BIN_DIR_CUDA=/home/user/llama.cpp/build-cuda
LLAMA_BIN_DIR_VULKAN=
LLAMA_BIN_DIR_VULKAN_ROCMFPX=
LLAMA_BIN_DIR_ROCM=
LLAMA_BIN_DIR_ROCM_FASTMTP=
DEFAULT_LLAMA_BACKEND=cuda
MODEL_DIR=/home/user/models
BACKEND_HOST=127.0.0.1
BACKEND_PORT=8080
PROXY_HOST=0.0.0.0
PROXY_PORT=8000
DEFAULT_MAX_TOKENS=512
GRAMMAR_DEFAULT_MAX_TOKENS=256
MODEL_LOAD_TIMEOUT_SECONDS=60
REQUEST_RESPONSE_LOG_DIR=.llm-server/request-logs
REQUEST_RESPONSE_LOG_RETENTION_DAYS=7
MODEL_STARTUP_FILE=
ENGINES_FILE=
PROXY_API_KEY=
```

未設定のbackend、および指定先に実行可能な `llama-server` がないbackendはWeb UIの選択肢から除外されます。そのため、ROCmを導入していないPCではROCm関連の値を空欄にできます。利用可能な `llama-server` が1つもなく、`engines.toml` にエンジンも無い場合だけ、設定エラーとして起動を中止します。`llama-server` が1つも無いときは `MODEL_DIR` は使いません。

`ENGINES_FILE` は外部エンジン定義ファイルのパスです。空欄ではプロジェクト直下の `engines.toml` を使います。相対パスはプロジェクトルートから解決されます。

`PROXY_API_KEY` を設定した場合は、Web UIの「Proxy API Key」に同じ値を入力してください。APIクライアントも `Authorization: Bearer <key>` が必要になります（`/v1/*` は `x-api-key: <key>` でも可。[APIキー](#apiキー)）。

GGUFモデル宛ての `/v1/chat/completions` で `max_tokens` がリクエストにない場合、proxyが `DEFAULT_MAX_TOKENS` を自動で追加します。`grammar` または `grammar_file` がある場合は `GRAMMAR_DEFAULT_MAX_TOKENS` を使います。外部エンジン宛て、および `/v1/messages` `/v1/responses` では追加しません（エンジン自身の既定に任せます）。

## 起動

```bash
./launch.sh
```

`launch.sh` はプロジェクトディレクトリへ移動してから `uv run python server.py` を実行します。`server.py` の引数もそのまま渡せます。

ブラウザで以下を開き、モデルと起動設定を選んで `Start` を押します。複数モデルを起動すると、`BACKEND_PORT` を開始ポートとして `8080`, `8081`, `8082`... のようにモデルごとの `llama-server` が別ポートで起動します。

`Backend` では利用可能なCUDA版、Vulkan版、Vulkan ROCmFPx版、またはROCm版をモデルごとに選択できます。同じモデルは一度に1プロセスだけ起動します。実行中モデルのBackendを変更する場合は `Restart` を押してください。ROCm版では、mmapされたモデルからHIPメモリへのコピーによるロード遅延を避けるため、proxyが `--direct-io` を自動的に追加します。CUDA版とVulkan版には追加しません。

```text
http://localhost:8000/
```

JSONやgrammar制約つきの出力を `message.content` に返したい場合は、Web UIで以下を選ぶのがおすすめです。

```text
Reasoning: off
Reasoning Format: none
```

Qwen系などのthinking対応モデルでは、reasoningが有効だと生成結果が `message.reasoning_content` に分離され、`message.content` が空になることがあります。

同じLAN内の別端末から使う場合は、UbuntuマシンのLAN IPを使います。

```text
http://<ubuntu-lan-ip>:8000/
```

backendの `llama-server` は `127.0.0.1` の各backendポートにのみ起動し、LAN公開はproxyの `0.0.0.0:8000` 側で行います。

Web UIから起動した `llama-server` のログは、`uv run python server.py` を実行しているターミナルに表示されます。

OpenAI互換APIのリクエスト/レスポンスは、モデルごとに `.llm-server/request-logs/` へJSON Lines形式で保存されます。ファイル名は `<model>-<hash>.YYYY-MM-DD.jsonl` です。`REQUEST_RESPONSE_LOG_RETENTION_DAYS` の既定値は `7` で、保存期間を過ぎたログは次回書き込み時に削除されます。

`/v1/models` の `id` がAPIで指定するモデル名です（外部エンジンはエンジンID、GGUFは `MODEL_DIR` からの相対パス）。既知の未ロードモデルを `model` に指定した場合、proxyが用途に合うモードでロードしてから転送します。`model` が未指定、`"local"`、または存在しない値の場合は、Running Modelsで設定した同用途の既定モデルへ転送します。既定モデルが起動していない場合は、最後に起動した同用途のモデルへフォールバックします。

Running Modelsの `Save Startup Profile` は、現在ロード中のモデルとchat/embeddings別の既定モデルの組み合わせをJSONファイルへ保存します。パス欄を空にすると `.llm-server/startup-profile.json` に保存されます。保存した構成を次回起動時に自動ロードするには、以下のどちらかでファイルを指定します。

```bash
uv run python server.py --startup-profile .llm-server/startup-profile.json
```

```env
MODEL_STARTUP_FILE=.llm-server/startup-profile.json
```

プロファイル内の相対パスはプロジェクトルートから解決されます。ロードはサーバー起動後にバックグラウンドで始まり、ロードできないモデルがあっても他のモデルのロードは続行されます。

モデル用途はGGUF先頭のarchitecture、pooling、embedding次元数から自動判定します。Web UIの `Mode` と `Pooling` でモデルごとに上書きできます。embeddingモデルは `llama-server --embeddings` で起動されるため、同じGGUFをchat用とembedding用に同時ロードすることはありません。実行中モデルの用途を変更した場合は `Restart` してください。

## 外部エンジン（engines.toml）

llama-server以外の推論サーバーを、起動コマンドを定義した「エンジン」として登録できます。1定義が1モデルIDです。モデルと設定はエンジンの起動コマンド側に固定されているので、proxyは起動・停止・転送だけを行います（Web UIの `Edit` はエンジンには出ません）。

```bash
cp engines.example.toml engines.toml   # パスを自分の環境に合わせて編集
```

`engines.toml` はマシン固有のパスを含むためgitの対象外です。proxyの起動時に1回だけ読みます。変更したらproxyを再起動してください。

```toml
[engines."my-strata-model"]
label   = "My Strata model"
cwd     = "/home/user/work/Strata"
command = ["/home/user/work/Strata/.venv/bin/python",
           "/home/user/work/Strata/terminal/serve/server.py",
           "--engine", "strata",
           "--config", "/home/user/work/Strata/strata-config.json",
           "--host", "{host}", "--port", "{port}"]
aliases = ["strata"]
load_timeout = 900
exclusive    = true
```

| キー | 必須 | 内容 |
| --- | --- | --- |
| テーブル名 | ○ | モデルID。APIの `model` とUIの識別子になります |
| `command` | ○ | 実行するargv。`{host}` `{port}` を置換します |
| `env` | | 追加する環境変数。値の `{host}` `{port}` を置換します。proxyの環境より優先します |
| `cwd` | | 作業ディレクトリ。省略時はプロジェクトルート |
| `label` | | UIの表示名。省略時はID |
| `aliases` | | `model` として受け付ける別名 |
| `load_timeout` | | readyを待つ秒数。省略時は `MODEL_LOAD_TIMEOUT_SECONDS` |
| `exclusive` | | `true` なら他のモデルと同時に動かしません（[排他起動](#排他起動exclusive)） |

- **IDはエンジン自身のモデル名にします**（Maya / Strataなら設定JSONの `model_name`）。proxyは転送時に `model` をこのIDへ書き換えるので、`model` を検査するエンジン（Strata）でも通ります。短い名前は `aliases` に置きます。YASAKANIは `model` を見ないのでIDは自由です。
- `{host}` は常に `127.0.0.1`、`{port}` は `BACKEND_PORT` から順に探した空きポートです。置換は単純な文字列置換なので、他の波括弧はそのまま残ります。
- **`{host}` は `command` か `env` で必ずエンジンに渡してください。** Maya / Strataの設定JSONは `"host": "0.0.0.0"` なので、渡さないと全インターフェースで待ち受けます。エンジンはloopbackだけで待ち受け、外部からの入口はproxyだけにします。
- エンジンのready判定は `GET /health` が200かつ `{"status": "ok"}` です。
- ID・別名に、空文字、`local`、`.gguf` で終わる名前は使えません。未知のキー、空の `command`、ID／別名の重複は起動時にエラーになります。
- エンジンの用途は `chat` 固定です。`/v1/embeddings` で指定すると `400 model_not_embedding_capable` になります。

### エンジンに渡る環境変数

エンジンの子プロセスには、proxyの環境からproxy自身の設定変数（`MODEL_DIR`、`PROXY_API_KEY`、`BACKEND_*`、`PROXY_*`、`LLAMA_BIN_DIR*`、`ENGINES_FILE`、`MODEL_STARTUP_FILE` など、`.env` で設定できる名前すべて）を除いたものに、定義の `env` を重ねて渡します。`.env` に書いたか、シェルで設定したかは問いません。たとえばYASAKANIの `launch.sh` は `MODEL_DIR` を読むので、proxyの `MODEL_DIR`（GGUF置き場）が渡ると誤ったモデルで起動してしまいます。それ以外の変数（`CUDA_VISIBLE_DEVICES` など）はそのまま渡ります。`llama-server` には今までどおりproxyの環境をそのまま渡します。

### エンジンとAPIキー

- エンジンにはAPIキーを渡しません。エンジン宛ての転送ではクライアントの `Authorization` も転送しません（`PROXY_API_KEY` がエンジンに渡らないようにするため）。GGUF宛ては今までどおり転送します。
- YASAKANIはloopbackで、キーなしで起動すればキーを要求しません。設定例のように `YASAKANI_API_KEY = ""` で、シェルにある値を打ち消してください。YASAKANIの `.api_key` は使いません。
- Maya / Strataは、次のどれかがあるとキーを要求し、クライアントには401が返ります: proxyを起動したシェルの `MAYA_API_KEY` / `STRATA_API_KEY`、設定JSONの `api_key` / `api_keys`。空文字の `STRATA_API_KEY` があるとStrataは起動せずに終了するので、`env` で空文字にして打ち消すこともできません。proxyを起動するシェルで次を実行し（変数名だけが表示されます）、これらが無いことを確認してください。

```bash
compgen -e | grep -E 'API_KEY|STRICT_MODEL'
```

- 注意: これはYASAKANIが「LANからはキー必須」としている保護を、proxy経由で外すことになります。LAN内の誰でもGPUを使える状態になります（GGUFモデルでも同じです）。制限したい場合は `PROXY_API_KEY` を設定してください。
- StrataとYASAKANIは、キーなしのとき別サイトのWebページからの要求を拒否しますが、proxyは `Origin` などを転送しないため、proxy経由ではこの拒否は働きません。LAN内の誰かが開いたWebページから、モデルの起動や切り替えを起こせる状態です。これも `PROXY_API_KEY` で制限できます。

### 排他起動（exclusive）

`exclusive = true` のエンジンはGPUをほぼ使い切る前提で、他のモデルと同時に動かしません。

- 排他エンジンを起動する前に、動いている他のモデル（ロード中のものを含む）をすべて停止します。
- 排他エンジンが動いている間に別のモデルを起動すると、先に排他エンジンを停止します。
- APIで停止中のモデルを名指しすると自動で起動するので、`model` を変えるだけで切り替わります。
- GGUFモデルは今までどおり複数同時に起動できます。
- 停止されるモデルで処理中・ロード待ちのリクエストは失敗します（503。ストリーミング中なら途中で切れます）。
- 2つのクライアントが別々の排他モデルを交互に呼ぶと、互いのロードを打ち切り合います。

### プロセスの停止

GGUF・エンジンとも、プロセスは新しいプロセスグループで起動し、停止時はグループ全体にSIGTERMを送り、15秒以内に消えなければSIGKILLします。Maya / Strataのように子プロセス（エンジン本体）を起動するサーバーでも、子まで回収します。親プロセスが自分で終了した場合も検知して残った子を回収し、終了コードが0以外なら状態を `error`、0なら `stopped` にします。ロードがready前に失敗した場合は、`load_timeout` を待たずに `503 model_load_failed` を返します。

### 既知の制限

- Maya / Strataのダッシュボードは使いません。無効にする設定はありませんが、APIと同じポートの `/` で返る静的ページで、`--open` を付けなければブラウザは開かず、loopback起動なのでLANからも見えません。ダッシュボード用のGPU監視スレッドは常に動きます。
- Strataの遅延ロード（`--lazy` / `idle_unload_s`）を使うと、`/health` はokでもモデルは未ロードという状態になります。proxyはそのまま転送し、初回リクエストが遅くなるだけです。
- エンジンのロード進捗は取れないため、UIではロード中を `loading` とだけ表示します。

## モデル起動設定

Web UIでモデルを選択すると、`Start` または `Restart` 時に以下の値を設定できます。数値欄を空欄にした場合、そのオプションはproxyから渡さず、使用中の `llama-server` とGGUFモデルの既定値に任せます。入力欄の薄い文字は例または代表的な既定値であり、入力済みの値ではありません。

| UI項目 | 指定できる値 | 説明 | `llama-server` オプション |
| --- | --- | --- | --- |
| `Backend` | `cuda`, `vulkan`, `vulkan-rocmfpx`, `rocm`, `rocm-fastmtp` | 使用する `llama-server` ビルドを選択します。`vulkan-rocmfpx` はLaurentZuijdwijk版、`rocm-fastmtp` はHauhauCSパッチ適用済みビルド向けです。設定はモデルごとに保存されます。 | 実行ファイルを切替 |
| `Use MMProj` | on / off | モデルと同じディレクトリから検出した `mmproj*.gguf` を使います。画像や音声などのマルチモーダル入力に必要です。対応するMMProjがない場合は選択できません。 | `--mmproj` |
| `Mode` | `auto`, `chat`, `embeddings` | モデルの用途です。`auto` はGGUFのarchitecture、pooling、embedding次元数から判定します。`embeddings` ではembedding専用モードで起動します。 | `--embeddings` |
| `Pooling` | `auto`, `mean`, `cls`, `last` | embeddingベクトルの集約方法です。`auto` はGGUFの設定を使います。chatモードでは使用しません。embeddingモデルに利用可能なpooling情報がない場合は明示指定が必要です。 | `--pooling` |
| `Context` | 整数または空欄 | promptを保持できるコンテキストサイズをtoken数で指定します。空欄ではGGUFから読み込まれる値を使います。値を大きくすると長い入力を扱えますが、KV cacheのメモリ使用量も増えます。 | `--ctx-size` |
| `GPU Layers` | `auto`, `all`, `custom` | VRAMへ配置するモデル層数です。`auto` はbackendに任せ、`all` は可能な限り全層、`custom` は指定した非負整数の層をGPUへ配置します。VRAMを超える指定ではロードに失敗する場合があります。 | `--n-gpu-layers` |
| `Threads` | 整数または空欄 | 生成に使用するCPU thread数です。空欄ではbackendの自動設定を使います。CPU推論やGPUへ配置されない処理の性能に影響します。 | `--threads` |
| `Batch` | 整数または空欄 | prompt処理で一度に扱える論理batchの最大token数です。大きいほどprompt処理が速くなる場合がありますが、メモリ使用量が増えます。 | `--batch-size` |
| `UBatch` | 整数または空欄 | 実際の計算単位となる物理batchの最大token数です。小さくするとピークメモリを抑えられますが、prompt処理が遅くなる場合があります。 | `--ubatch-size` |
| `Parallel` | 整数または空欄 | 同時処理に使うserver slot数です。空欄ではbackendが自動決定します。値を増やすと同時リクエストを処理しやすくなりますが、Contextとメモリをslot間で使用します。 | `--parallel` |
| `MTP` | `auto`, `on`, `off` | Multi-Token Predictionによるspeculative decodingです。`auto` はGGUFの`nextn_predict_layers`メタデータを検出したchatモデルで有効化します。`on` は非対応GGUFでは起動エラーになります。 | `--spec-type draft-mtp` |
| `MTP Draft Tokens` | 1以上の整数または空欄 | MTPヘッドが先読みする最大token数です。空欄では通常`3`、Qwen3.8 Flash Next ROCmFPxでは`4`を使います。大きすぎる値では受理率が下がり、逆に遅くなる場合があります。 | `--spec-draft-n-max` |
| `Flash Attention` | `auto`, `on`, `off` | Flash Attentionの使用方法です。`auto` はbackendとデバイスの対応状況に任せます。対応環境では速度向上やメモリ削減が期待できます。 | `--flash-attn` |
| `K Cache Type` | `auto`, `f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1` | KV cacheのK側の型です。`auto`ではbackend既定値を使います。量子化型はContextあたりのメモリを削減します。 | `--cache-type-k` |
| `V Cache Type` | `auto`, `f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1` | KV cacheのV側の型です。`auto`ではbackend既定値を使います。 | `--cache-type-v` |
| `Reasoning` | `off`, `auto`, `on` | chat templateのreasoning/thinking機能を無効化、自動判定、または有効化します。embeddingモードでは通常使用しません。 | `--reasoning` |
| `Reasoning Effort` | 未指定、`default`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` | chat templateへ渡すreasoning強度です。未指定ではllama.cppとモデルの既定値を使います。APIリクエストの`reasoning_effort`でも上書きできます。 | `--reasoning-effort` |
| `Preserve Reasoning` | on / off | multi-turn会話の履歴にreasoningを保持します。対応chat templateを使うagent用途向けです。 | `--reasoning-preserve`, `--no-reasoning-preserve` |
| `Reasoning Budget` | `-1`以上の整数または空欄 | reasoningに使用するtoken予算です。`-1`は無制限、`0`は即時終了、正の整数は上限token数です。空欄ではllama.cppの既定値を使います。 | `--reasoning-budget` |
| `Reasoning Format` | `none`, `auto`, `deepseek`, `deepseek-legacy` | thinking部分をレスポンスから抽出する形式を指定します。`none` は抽出せず `message.content` に残し、`auto` はtemplateから判定します。`deepseek` 系は対応するthought tagを解析します。 | `--reasoning-format` |

### Contextとembeddingの注意点

`Context` はchatモデルだけでなくembeddingモデルにも適用されます。実際の1リクエストあたりの上限は、指定したContext、モデルの学習時Context、`Parallel` によるslot構成などからbackendが決定します。起動ログの `n_ctx`、`n_ctx_seq`、`new slot, n_ctx = ...` が実際に割り当てられた値です。

embeddingではpooling方式やモデル構造により、入力全体を1回のUBatchで処理する必要があります。この場合はContextが十分でも `UBatch` が入力token数より小さいと処理できません。長文をembeddingする場合は、`Context`、`Batch`、`UBatch` を想定する最大入力token数以上に設定してください。値を大きくするとメモリ消費も増えるため、ロードログと実際の入力長を見ながら調整します。

設定はモデルごとに `.llm-server/model-settings.json` へ保存されます。Running Modelsの `Use` で選んだchat/embeddings別の既定モデルも同じファイルへ保存されます。APIリクエストで既知の未ロードモデルが自動ロードされる場合も、そのモデルの保存済み設定が使われます。実行中のモデルに変更を反映するには `Restart` を押してください。

起動プロファイルは、保存時点で実行中またはロード中のモデルだけを `models` 配列に保存します。必要に応じてJSONを手編集し、`model`、`backend`、`ctx_size`、`mode` などWeb UIと同じ起動設定を調整できます。

### MTPの注意点

MTPは、MTPヘッドを内包しGGUFメタデータに`*.nextn_predict_layers`を持つ対応architecture（現在はQwen3.5/3.6/3.8、Step3.5系、Cohere2 MoE）と、別ファイルのMTP draftを本体GGUFと同じディレクトリに置く構成で利用できます。`MTP: auto`では対応モデルだけに`--spec-type draft-mtp`を追加し、外部draftモデルを検出した場合は`--spec-draft-model`も追加します。非対応モデルの起動方法は変更しません。生成レスポンスの`timings.draft_n`と`timings.draft_n_accepted`で、draft token数と受理数を確認できます。

外部draftモデルは、同一ディレクトリ内の`mtp*.gguf`から自動検出します。`rocm-fastmtp` Backendでは`*-FastMTP-*.gguf`、`vulkan-rocmfpx` BackendのQwen3.8 Flash Nextでは`*-Flash-Next-MTP-*.gguf`も検出します。これらのsidecarはモデル一覧には表示しません。Qwen3.8 Flash Nextではモデルカード推奨の`--spec-draft-adaptive --spec-draft-n-min 2`も自動追加し、空欄のMTP Draft Tokensは`4`になります。明示的な`--spec-draft-model`パス指定のUIはまだありません。

### Qwen3.8 Flash Next ROCmFP4

[LaurentZuijdwijk/llama.cpp](https://github.com/LaurentZuijdwijk/llama.cpp) の `vulkan/qwen4exp-rocmfpx` ビルドを次のように登録します。

```env
LLAMA_BIN_DIR_VULKAN_ROCMFPX=/home/user/work/llama.cpp-qwen38-rocmfpx/build/bin
MODEL_LOAD_TIMEOUT_SECONDS=180
```

[agentionai/Qwen3.8-Flash-Next-ROCmFP4-FAST-imatrix-GGUF](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-ROCmFP4-FAST-imatrix-GGUF) のPLE16本体、MTP、MMProjを同じディレクトリへ置くとすべて自動検出されます。Web UIでは次の設定が推奨です。

```text
Backend: Vulkan ROCmFPx (Qwen3.8 fork)
Use MMProj: on
GPU Layers: all
Context: 32768
Batch: 2048
UBatch: 512
Parallel: 1
MTP: auto
MTP Draft Tokens: 4（空欄でも可）
Flash Attention: on
K Cache Type: q8_0
V Cache Type: q8_0
```

PLE16版はn-gram tableが分割済みなので`--ngram-on-disk`は不要です。約87 GiBの本体にMTPとMMProjも加わるため、96 GiB VRAM構成ではContextを段階的に増やしてください。ロードに1分以上かかるため、`MODEL_LOAD_TIMEOUT_SECONDS=180`を推奨します。

HauhauCS FastMTPを使う場合は、対象モデルと対応する`*-FastMTP-*.gguf`を同じディレクトリに置き、Web UIで`Backend: ROCm FastMTP (patched)`、`MTP: auto`または`on`を選びます。patched binaryは次の環境変数で指定します。

```env
LLAMA_BIN_DIR_ROCM_FASTMTP=/home/user/work/FastMTP-llama.cpp/build-hip/bin
```

Qwen3.8で短めのreasoningを使うリクエスト例です。モデルによってreasoningだけで多くのtokenを使うため、`max_tokens`は回答まで含む十分な値にします。

```json
{
  "reasoning_effort": "low",
  "max_tokens": 1536
}
```

> [!IMPORTANT]
> llama.cppで内包型MTPに対応するarchitectureが追加された場合は、`llm_server/models.py`の`EMBEDDED_MTP_ARCHITECTURES`も更新してください。更新しないと、`*.nextn_predict_layers`を持つ新しい対応GGUFでも`MTP: auto`では検出されません。llama.cppの各model実装で`LLM_GRAPH_TYPE_DECODER_MTP`を処理するarchitectureを確認し、検出対象とテストを追加してください。

## OpenAI互換API

通常の非streamingリクエスト:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local",
    "messages": [
      {"role": "user", "content": "短い俳句を書いて"}
    ],
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 40,
    "max_tokens": 128,
    "stream": false
  }'
```

streamingリクエスト:

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local",
    "messages": [
      {"role": "user", "content": "ローカルLLMの利点を3つ"}
    ],
    "stream": true
  }'
```

embeddingリクエスト:

```bash
curl http://localhost:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Abiray/harrier-oss-v1-27b-GGUF/harrier-27b-Q4_K_M.gguf",
    "input": ["検索対象の文章", "もう1つの文章"],
    "encoding_format": "float"
  }'
```

OpenAI Pythonクライアント:

```python
from openai import OpenAI

client = OpenAI(api_key="dummy", base_url="http://localhost:8000/v1")
result = client.embeddings.create(
    model="Abiray/harrier-oss-v1-27b-GGUF/harrier-27b-Q4_K_M.gguf",
    input=["検索対象の文章", "もう1つの文章"],
    encoding_format="float",
)
print(len(result.data[0].embedding))
```

`input` は文字列、文字列配列、token ID配列を指定できます。`encoding_format` は `float` または `base64` です。`dimensions` とstreamingは現在のbackendでは対応していないため、proxyが `400 unsupported_parameter` を返します。

embeddingモデルを `/v1/chat/completions` に指定した場合は `400 model_not_chat_capable`、chatモデルを `/v1/embeddings` に指定した場合は `400 model_not_embedding_capable` になります。

`grammar` を直接指定:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local",
    "messages": [
      {"role": "user", "content": "JSONで thought と answer を返して"}
    ],
    "grammar": "root ::= \"ok\"",
    "stream": false
  }'
```

`grammar_file` を指定:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local",
    "messages": [
      {"role": "user", "content": "thought と answer を持つJSONで返して"}
    ],
    "grammar_file": "structured_cot_short.gbnf",
    "max_tokens": 256,
    "stream": false
  }'
```

`grammar_file` は `./grammars/` 配下のみ許可されます。絶対パス、`../`、存在しないファイルは400エラーになります。

`grammar` / `grammar_file` 利用時は、文法上まだ続けられる出力をモデルが繰り返す場合があります。このproxyは `max_tokens` 未指定時に `GRAMMAR_DEFAULT_MAX_TOKENS` を自動設定しますが、用途が短いJSONに限定される場合はリクエスト側で `128` から `256` 程度を明示するのもおすすめです。

## Anthropic Messages API / OpenAI Responses API

| パス | 形式 | 主なクライアント | 接続先の指定 |
| --- | --- | --- | --- |
| `POST /v1/messages` | Anthropic Messages API | Claude Code、Anthropic SDK | `ANTHROPIC_BASE_URL=http://<host>:8000` |
| `POST /v1/messages/count_tokens` | 同上（トークン数だけ返す） | 同上 | 同上 |
| `POST /v1/responses` | OpenAI Responses API | Codex CLI、OpenAI Agents SDK | base URL `http://<host>:8000/v1` |

- proxyは本文を変換しません。`model` でルーティングし（`/v1/chat/completions` と同じ規則）、`model` を解決後のIDに書き換えてそのまま転送します。`stream: true` は受け取った順に中継します。
- `max_tokens` は追加しません。`grammar_file` の展開も行いません。
- `anthropic-version` と `anthropic-beta` ヘッダーを転送します。
- エンジンのエラー応答（400以上）は、ステータス・`Content-Type`・本文を変えずに返します。対応していないパスでは、エンジンが返したエラーがそのまま返ります。proxy自身のエラー（認証、モデル未ロードなど）は `{"error": {"message", "type", "param", "code"}}` 形式です。
- embedding用に起動したGGUFを指定すると `400 model_not_chat_capable` になります。
- `GET` / `DELETE /v1/responses/{id}` と `POST /v1/responses/{id}/cancel` は転送しません（`model` が無く、宛先を決められないため）。

```bash
curl http://localhost:8000/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{
    "model": "my-maya-model",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "hello"}]
  }'
```

```bash
curl http://localhost:8000/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model": "my-strata-model", "input": "hello"}'
```

Claude Codeから使う場合:

```bash
ANTHROPIC_BASE_URL=http://<host>:8000 claude
```

Claude Codeは `claude-...` というモデル名を送ります。一致するモデルが無い名前は、稼働中の既定chatモデル（無ければ最後に起動したchatモデル）へ転送されます。何も動いていないときに自動起動させたい場合は、`engines.toml` の `aliases` にその名前を入れるか、クライアント側のモデル名をエンジンIDにしてください。

エンジン別の対応状況（○は転送先が対応、×はエンジンのエラーがそのまま返ります）:

| | llama-server | Maya | Strata | YASAKANI |
| --- | --- | --- | --- | --- |
| `/v1/chat/completions` | ○ | ○ | ○ | ○ |
| `/v1/messages` | ○ | ○ | ○ | × |
| `/v1/messages/count_tokens` | ○ | ×（404。計数は独自の `/api/tokens`） | ○ | × |
| `/v1/responses` | ○ | ○ | ○ | × |
| `previous_response_id` | - | `store: true` で送った応答だけ後から参照できる（再起動・切り替え後に参照できるかは未確認） | 使えない（応答を保存しない） | - |

リクエストログには3パスとも記録されます。ストリーム応答は形式ごとに1つの応答へまとめて保存します。ストリームの途中でエンジンが失敗イベントを返した場合は `stream_error_event`、終端イベント（`[DONE]`、`message_stop`、`response.completed` など）を受け取らずに切れた場合は `stream_incomplete` としてerrorに分類し、それまでの本文も残します（クライアントへ返す内容は変えません）。

## `/v1/chat/completions` リクエスト項目

このproxyは、リクエストJSONをほぼそのままbackendの `llama-server` へ転送します。proxy側で独自に処理するのは `grammar_file` と `max_tokens` の自動補完です。

`max_tokens` が未指定の場合、`grammar` または `grammar_file` があれば `GRAMMAR_DEFAULT_MAX_TOKENS`、なければ `DEFAULT_MAX_TOKENS` が自動で入ります。

### 基本項目

| 項目 | 説明 | 例 |
| --- | --- | --- |
| `model` | `/v1/models` の `id` です。既知の未ロードモデルなら自動ロードされます。未指定、`"local"`、存在しない値はRunning Modelsで選んだ同用途の既定モデルへフォールバックし、既定モデルが起動していない場合は最後に起動した同用途のモデルを使います。 | `"model": "Qwen/Qwen3.gguf"` |
| `messages` | 必須。会話履歴です。各要素に `role` と `content` を指定します。 | `"messages": [{"role": "user", "content": "こんにちは"}]` |
| `stream` | `true` ならServer-Sent Eventsで逐次返します。 | `"stream": true` |
| `stream_options` | streaming時の追加オプションです。`include_usage` を使うと最後にusage情報を含めます。 | `"stream_options": {"include_usage": true}` |
| `max_tokens` | 最大生成トークン数です。未指定時はproxyが自動設定します。 | `"max_tokens": 256` |
| `max_completion_tokens` | `max_tokens` 相当のOpenAI互換名です。 | `"max_completion_tokens": 256` |
| `n_predict` | llama.cpp名の最大生成トークン数です。指定すると `max_tokens` より優先されます。 | `"n_predict": 256` |
| `n` | 生成候補数です。通常は `1` で使います。 | `"n": 1` |
| `stop` | 生成を止める文字列です。文字列または配列を指定できます。 | `"stop": ["\nUser:", "</s>"]` |
| `seed` | 乱数シードです。再現性を上げたい場合に指定します。 | `"seed": 1234` |

基本例:

```json
{
  "model": "local",
  "messages": [
    {"role": "system", "content": "簡潔に答えてください。"},
    {"role": "user", "content": "ローカルLLMの利点を3つ"}
  ],
  "temperature": 0.7,
  "top_p": 0.95,
  "max_tokens": 128,
  "stream": false
}
```

### `messages` の形式

| 項目 | 説明 | 例 |
| --- | --- | --- |
| `role` | 発話者です。主に `system`、`user`、`assistant`、`tool` を使います。 | `"role": "user"` |
| `content` | メッセージ本文です。文字列、`null`、またはcontent part配列を指定できます。 | `"content": "俳句を書いて"` |
| `tool_calls` | assistant側のツール呼び出し履歴です。tool callingを使う場合に指定します。 | `"tool_calls": [...]` |
| `reasoning_content` | reasoning対応モデルの思考履歴を保持したい場合に使います。テンプレート側の対応が必要です。 | `"reasoning_content": "..."` |

content part配列の例:

```json
{
  "role": "user",
  "content": [
    {"type": "text", "text": "この画像を説明して"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
  ]
}
```

音声入力を使う場合:

```json
{
  "role": "user",
  "content": [
    {
      "type": "input_audio",
      "input_audio": {
        "data": "...base64...",
        "format": "wav"
      }
    }
  ]
}
```

画像や音声は、backend起動時に対応モデルや `mmproj` などが必要です。

### サンプリング項目

| 項目 | 説明 | 例 |
| --- | --- | --- |
| `temperature` | 出力のランダムさです。低いほど決定的、高いほど多様になります。 | `"temperature": 0.7` |
| `top_p` | nucleus samplingのしきい値です。候補確率の累積がこの値までのtokenから選びます。 | `"top_p": 0.95` |
| `top_k` | 上位K個のtokenだけを候補にします。`0` で無効です。 | `"top_k": 40` |
| `min_p` | 最高確率tokenに対する相対しきい値です。低確率tokenを落とします。 | `"min_p": 0.05` |
| `top_n_sigma` | 平均から指定sigma以内のtokenを使うサンプリングです。負値で無効です。 | `"top_n_sigma": -1` |
| `typical_p` | locally typical samplingです。`1.0` でほぼ無効です。 | `"typical_p": 1.0` |
| `xtc_probability` | XTC samplingを使う確率です。`0.0` で無効です。 | `"xtc_probability": 0.0` |
| `xtc_threshold` | XTC samplingのしきい値です。 | `"xtc_threshold": 0.1` |
| `dynatemp_range` | dynamic temperatureの変動幅です。`0.0` で無効です。 | `"dynatemp_range": 0.0` |
| `dynatemp_exponent` | dynamic temperatureの変化カーブです。 | `"dynatemp_exponent": 1.0` |
| `repeat_last_n` | 繰り返しペナルティを見る直近token数です。`-1` でcontext全体です。 | `"repeat_last_n": 64` |
| `repeat_penalty` | 繰り返しtokenへのペナルティです。`1.0` で無効です。 | `"repeat_penalty": 1.1` |
| `frequency_penalty` | 出現頻度に応じたペナルティです。 | `"frequency_penalty": 0.0` |
| `presence_penalty` | 既出tokenへのペナルティです。 | `"presence_penalty": 0.0` |
| `dry_multiplier` | DRY repetition penaltyの強さです。`0.0` で無効です。 | `"dry_multiplier": 0.8` |
| `dry_base` | DRY penaltyのベース値です。 | `"dry_base": 1.75` |
| `dry_allowed_length` | DRYで許容する繰り返し長です。 | `"dry_allowed_length": 2` |
| `dry_penalty_last_n` | DRY penaltyを見る直近token数です。 | `"dry_penalty_last_n": -1` |
| `dry_sequence_breakers` | DRYの繰り返し判定を切る文字列です。 | `"dry_sequence_breakers": ["\n", ":", "\""]` |
| `mirostat` | Mirostat samplingです。`0` 無効、`1` Mirostat、`2` Mirostat 2.0です。 | `"mirostat": 0` |
| `mirostat_tau` | Mirostatの目標entropyです。 | `"mirostat_tau": 5.0` |
| `mirostat_eta` | Mirostatの学習率です。 | `"mirostat_eta": 0.1` |
| `adaptive_target` | adaptive-pの目標確率です。負値で無効です。 | `"adaptive_target": -1` |
| `adaptive_decay` | adaptive-pの減衰率です。 | `"adaptive_decay": 0.9` |
| `samplers` | samplerの順序を指定します。配列または短縮文字列を指定できます。 | `"samplers": ["top_k", "top_p", "temperature"]` |
| `min_keep` | sampler後に最低限残す候補token数です。 | `"min_keep": 1` |
| `ignore_eos` | EOSを無視して生成を続けます。 | `"ignore_eos": false` |
| `logit_bias` | token IDや文字列にbiasをかけます。falseは生成禁止扱いです。 | `"logit_bias": {"</think>": -5}` |

creative寄りの例:

```json
{
  "messages": [{"role": "user", "content": "短い物語を書いて"}],
  "temperature": 0.9,
  "top_p": 0.95,
  "top_k": 50,
  "repeat_penalty": 1.05,
  "max_tokens": 300
}
```

安定寄りの例:

```json
{
  "messages": [{"role": "user", "content": "要点だけ箇条書きで説明して"}],
  "temperature": 0.2,
  "top_p": 0.8,
  "top_k": 20,
  "max_tokens": 160
}
```

### logprobs

| 項目 | 説明 | 例 |
| --- | --- | --- |
| `logprobs` | OpenAI互換のlogprobs要求です。`true` にするとtoken確率情報を要求します。 | `"logprobs": true` |
| `top_logprobs` | `logprobs: true` のとき、上位何件を返すかです。 | `"top_logprobs": 5` |
| `n_probs` | llama.cpp名の確率情報件数です。 | `"n_probs": 5` |
| `post_sampling_probs` | sampling後の確率情報を返すための llama.cpp 独自項目です。 | `"post_sampling_probs": true` |

```json
{
  "messages": [{"role": "user", "content": "yes か no で答えて"}],
  "max_tokens": 4,
  "logprobs": true,
  "top_logprobs": 5
}
```

### Grammar / JSON制約

| 項目 | 説明 | 例 |
| --- | --- | --- |
| `grammar` | GBNF文字列を直接指定して出力を制約します。 | `"grammar": "root ::= \"ok\""` |
| `grammar_file` | proxy独自項目です。`./grammars/` 配下のGBNFファイル名を指定します。backendへは `grammar` として転送されます。 | `"grammar_file": "structured_cot_short.gbnf"` |
| `json_schema` | JSON Schemaを指定します。llama.cpp側でGBNFへ変換されます。 | `"json_schema": {"type": "object"}` |
| `response_format` | OpenAI風の出力形式指定です。`text`、`json_object`、`json_schema` を使います。 | `"response_format": {"type": "json_object"}` |
| `grammar_lazy` | grammarをlazy適用します。通常は不要です。使う場合はtrigger指定も必要です。 | `"grammar_lazy": true` |
| `grammar_triggers` | lazy grammarを開始するtriggerです。tool callingや高度な制約向けです。 | `"grammar_triggers": [...]` |
| `preserved_tokens` | grammar triggerなどで保持したい特殊token文字列です。 | `"preserved_tokens": ["<tool_call>"]` |

`grammar` と `json_schema` は同時に使えません。`grammar_file` は絶対パス、`../`、存在しないファイルを拒否します。

JSON objectを強制する例:

```json
{
  "messages": [{"role": "user", "content": "name と age をJSONで返して"}],
  "response_format": {"type": "json_object"},
  "max_tokens": 128
}
```

schemaつきJSONの例:

```json
{
  "messages": [{"role": "user", "content": "架空の人物を1人作って"}],
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "schema": {
        "type": "object",
        "properties": {
          "name": {"type": "string"},
          "age": {"type": "integer"}
        },
        "required": ["name", "age"]
      }
    }
  },
  "max_tokens": 128
}
```

GBNFファイル指定の例:

```json
{
  "messages": [{"role": "user", "content": "thought と answer を持つJSONで返して"}],
  "grammar_file": "structured_cot_short.gbnf",
  "max_tokens": 256
}
```

### Reasoning / thinking

| 項目 | 説明 | 例 |
| --- | --- | --- |
| `reasoning_format` | reasoningの返し方です。`none` は未解析で `message.content` に残し、`deepseek` は `message.reasoning_content` に分離し、`deepseek-legacy` はcontentにもtagを残します。 | `"reasoning_format": "none"` |
| `thinking_budget_tokens` | thinking対応テンプレートで思考に使うtoken予算です。 | `"thinking_budget_tokens": 128` |
| `chat_template_kwargs` | chat templateへ渡す追加引数です。thinkingのON/OFFなどに使います。 | `"chat_template_kwargs": {"enable_thinking": false}` |
| `add_generation_prompt` | chat template末尾にassistant生成開始promptを追加するかです。通常は `true` です。 | `"add_generation_prompt": true` |
| `generation_prompt` | parser向けに、templateがprefillした生成開始文字列を明示します。通常は自動値で足ります。 | `"generation_prompt": "assistant:"` |

thinkingをcontentへ出したい例:

```json
{
  "messages": [{"role": "user", "content": "短く考えて答えて"}],
  "reasoning_format": "none",
  "thinking_budget_tokens": 64,
  "max_tokens": 256
}
```

thinkingを切りたい例:

```json
{
  "messages": [{"role": "user", "content": "結論だけ答えて"}],
  "chat_template_kwargs": {"enable_thinking": false},
  "reasoning_format": "none",
  "max_tokens": 128
}
```

### Tool calling

| 項目 | 説明 | 例 |
| --- | --- | --- |
| `tools` | OpenAI互換のfunction tool定義です。backendのJinja template対応が必要です。 | `"tools": [{"type": "function", "function": {...}}]` |
| `tool_choice` | tool使用方針です。`auto`、`none`、または特定function指定を使います。 | `"tool_choice": "auto"` |
| `parallel_tool_calls` | 複数tool callを許可します。templateが対応している場合のみ有効です。 | `"parallel_tool_calls": true` |
| `parse_tool_calls` | 生成結果からtool callをparseするかです。通常はtools利用時に自動設定されます。 | `"parse_tool_calls": true` |

```json
{
  "messages": [{"role": "user", "content": "東京の天気を調べて"}],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "指定地点の天気を返す",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"}
          },
          "required": ["location"]
        }
      }
    }
  ],
  "tool_choice": "auto"
}
```

### llama.cpp 独自・上級項目

| 項目 | 説明 | 例 |
| --- | --- | --- |
| `cache_prompt` | prompt cacheを使うかです。backend起動設定の既定値を上書きします。 | `"cache_prompt": true` |
| `return_tokens` | token ID列などをレスポンスに含めます。デバッグ向けです。 | `"return_tokens": true` |
| `return_progress` | prompt処理の進捗情報を返します。 | `"return_progress": true` |
| `timings_per_token` | tokenごとのtiming情報を返します。 | `"timings_per_token": true` |
| `n_keep` | context shift時などに先頭から保持するtoken数です。 | `"n_keep": 0` |
| `n_discard` | context shift時などに破棄するtoken数です。 | `"n_discard": 0` |
| `n_cmpl` | llama.cpp名の生成候補数です。OpenAI互換の `n` と似ています。 | `"n_cmpl": 1` |
| `n_cache_reuse` | prompt cache再利用を試みる最小chunkサイズです。 | `"n_cache_reuse": 0` |
| `t_max_predict_ms` | 生成に使う最大時間をミリ秒で指定します。 | `"t_max_predict_ms": 10000` |
| `response_fields` | レスポンスに含めるフィールドを絞るための項目です。 | `"response_fields": ["content", "timings"]` |
| `backend_sampling` | experimentalなbackend samplingを有効化します。 | `"backend_sampling": false` |
| `lora` | 読み込み済みLoRAの適用をリクエスト単位で指定します。 | `"lora": [{"id": 0, "scale": 0.8}]` |
| `speculative.n_min` | speculative decodingの最小draft token数です。 | `"speculative.n_min": 0` |
| `speculative.n_max` | speculative decodingの最大draft token数です。 | `"speculative.n_max": 16` |
| `speculative.p_min` | speculative decodingで採用する最小確率です。 | `"speculative.p_min": 0.75` |
| `speculative.type` | speculative decoding方式です。 | `"speculative.type": "draft"` |
| `speculative.ngram_size_n` | n-gram speculative decoding用のn値です。 | `"speculative.ngram_size_n": 3` |
| `speculative.ngram_size_m` | n-gram speculative decoding用のm値です。 | `"speculative.ngram_size_m": 5` |
| `speculative.ngram_m_hits` | n-gram speculative decodingのhit数しきい値です。 | `"speculative.ngram_m_hits": 1` |

debug寄りの例:

```json
{
  "messages": [{"role": "user", "content": "hello"}],
  "max_tokens": 32,
  "cache_prompt": true,
  "return_tokens": true,
  "timings_per_token": true
}
```

## APIキー

`PROXY_API_KEY` が空ならキー不要です。設定すると全APIで必須になります。`/v1/*` は `Authorization: Bearer <key>` に加えて、Anthropic系クライアントが使う `x-api-key: <key>` でも受け付けます。管理API（`/api/*`）は `Authorization` だけです（`/api/logs` と `/api/logs/stream` は `api_key` クエリでも可）。

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "hello"}],
    "stream": false
  }'
```

## 補足

- `/api/models` は `MODEL_DIR` 配下の `.gguf` を再帰検索します。LM Studioのシンボリックリンク先も探索対象です。
- GGUFメタデータはテンソル本体を読まず、ファイルのパス・サイズ・更新時刻をキーにプロセス内でキャッシュします。
- 分割GGUFは `00001-of-xxxxx.gguf` の先頭shardだけをモデルとして列挙し、そのメタデータを使います。
- `mmproj*.gguf` はモデル一覧から除外し、同じディレクトリの対応モデルに関連付けます。
- proxyが終了すると、このproxyから起動した `llama-server` と外部エンジンも停止します。
