# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Lương Thị Hồng Hạnh
- MSSV: 2A202603748
- Link repo và commit code đã chạy: https://github.com/hatrang200715/K5-L3B-Track3-Day18-LuongThiHongHanh-2A202603748-MemorySystems4Agent — commit làm mốc nộp bài: `42f01bb` (nhánh `main`)
- Python, hệ điều hành, lệnh cài đặt và chạy: Python 3.15.0, macOS. Tạo môi trường và chạy lại toàn bộ:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q   # log: lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q      # log: lab/results/pytest-student.txt
python lab/src/benchmark.py                            # log: lab/results/benchmark.txt
python lab/tools/test_lab.py lab/tests/student/test_bonus.py -k "not decay and not live" -v  # log: lab/results/bonus-confidence.txt
python lab/tools/test_lab.py lab/tests/student/test_bonus.py -k "decay and not live" -v      # log: lab/results/bonus-decay.txt
python lab/tools/test_lab.py lab/tests/student/test_bonus.py -k live -v                      # log: lab/results/bonus-live-stub.txt
# Bonus B3 (live, tuỳ chọn — cần API key):
python -m pip install -r lab/config/requirements-live.txt
# copy lab/config/env.example -> .env ở gốc repo, điền OPENAI_API_KEY, bỏ comment LAB_FORCE_OFFLINE,
# rồi chạy demo script ở mục Bonus B3 bên dưới            # log: lab/results/bonus-live.txt
```

Toàn bộ phần bắt buộc chạy offline, không cần API key (live mode chỉ bật khi có `.env` đầy đủ). Log trong `lab/results/` là output thật của các lệnh trên trên code đã nộp.

## Thiết kế CP1–CP3

**Ba lớp nhớ.** Short-term là danh sách message gần nhất giữ nguyên văn trong `CompactMemoryManager` (mỗi thread một state riêng: `messages`, `summary`, `compactions`). Persistent memory là file `state/profiles/<user>/User.md` do `UserProfileStore` quản lý, mỗi user một file riêng, đọc lại được sau khi tạo lại instance. Compact memory là lớp trung gian: khi tổng token (summary + messages, đo bằng cùng `estimate_tokens`) vượt `threshold_tokens` thì phần message cũ (trừ `keep_messages` gần nhất) được nén vào summary.

**Estimator.** `estimate_tokens` xấp xỉ `len(text) / 4` ký tự một token, trả 0 cho chuỗi rỗng/toàn khoảng trắng. Cùng một estimator được dùng ở cả hai agent và ở benchmark để các cột token so sánh được với nhau.

**Định dạng hồ sơ.** `User.md` lưu dạng dòng `- <nhãn>: <giá trị>` theo `PROFILE_FIELDS` (Tên, Nơi ở hiện tại, Nghề nghiệp hiện tại, Style trả lời mong muốn, Mối quan tâm kỹ thuật, Đồ uống yêu thích, Món ăn yêu thích, Thú cưng). Khi merge fact mới, mình parse lại file thành dict, ghi đè giá trị cũ (correction), riêng style trả lời giữ lần nói đầu vì các lần sau chỉ là nhắc lại preference chứ không phải đính chính. File chỉ được ghi lại khi nội dung thực sự thay đổi.

**Trích fact.** `extract_profile_updates` tách câu rồi tách mệnh đề (dấu `, ; :`), và loại theo từng lớp: (1) câu có dấu `?` hoặc chứa cụm yêu cầu truy xuất ("nhắc lại", "hỏi lại", "nhớ lại", "nhắc giúp"…) — đây là câu hỏi ở thể khẳng định, không được ghi vào hồ sơ; (2) mệnh đề bắt đầu bằng "nếu", "đừng", "lúc đầu", "trước đây/trước đó" hoặc chứa tín hiệu nhiễu ("câu đùa", "chỉ là", "nơi đi họp", "bay ra họp", "ví dụ cũ"); (3) địa danh/nghề đứng sau tín hiệu phủ định trong 24 ký tự ("không còn ở", "không sống ở", "không làm", "nhắc", "chưa"…). Fact dương tính còn lại mới được ghi, giá trị ghi sau đè giá trị trước trong cùng một lượt để xử lý đính chính. Điều này xử lý được các ca trong dataset: "Hà Nội chỉ là nơi đi họp", "Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer", "giờ mình chuyển sang sống ở Huế", "mình đang ở Đà Nẵng… dù trước đó có nhắc Huế".

**Tách user/thread.** `UserProfileStore` yêu cầu user id khớp `^[A-Za-z0-9][A-Za-z0-9._-]*$`, từ chối bằng `ValueError` các id như `../../outside`, `C:/outside` nên đường dẫn không thể thoát khỏi thư mục profile. `CompactMemoryManager` dùng key `<user_id>::<thread_id>`; hai user trùng tên thread không dùng chung lịch sử, summary hay counter. Counter token của Advanced keyed theo cặp `(user_id, thread_id)`.

**Luồng một lượt của Advanced** (đúng thứ tự hợp đồng): trích fact → cập nhật `User.md` → append user message vào compact (có thể kích hoạt compact) → đo prompt = profile + summary + recent (message hiện tại đã nằm trong recent nên chỉ đếm đúng một lần) → sinh response từ hồ sơ và ngữ cảnh thread → append assistant → cộng counter (`token_usage` += user + assistant của lượt).

## Hai bảng benchmark CP4

Bảng chạy thật từ `python lab/src/benchmark.py`, log đầy đủ ở `lab/results/benchmark.txt`:

**Standard benchmark — 10 conversation, 101 lượt, 14 câu recall**

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---|---|---|---|---|---|
| Baseline | 3310 | 14416 | 0.0 | 2.0 | 0 | 0 |
| Advanced | 5982 | 32448 | 1.0 | 4.929 | 417 | 3 |

**Long-context stress benchmark — 1 conversation, 16 lượt, 3 câu recall**

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---|---|---|---|---|---|
| Baseline | 4768 | 37707 | 0.0 | 2.0 | 0 | 0 |
| Advanced | 2965 | 8610 | 1.0 | 4.667 | 325 | 12 |

**Định nghĩa chỉ số.** Recall: chuẩn hoá Unicode NFC + `casefold()` cả đáp án và chuỗi kỳ vọng, khớp đủ tất cả chuỗi = 1, một phần = 0.5, không có = 0, `expected` rỗng = 0. Response quality (0–5, heuristic tự định nghĩa): 1 điểm nếu câu trả lời không rỗng; +3 nếu recall trọn vẹn, +1 nếu chỉ khớp một phần; +1 nếu câu trả lời gọn (≤ 200 ký tự). Đây là phép đo hình thức + khớp chuỗi, không phải đánh giá ngữ nghĩa của một LLM judge thật. Agent tokens only: tổng ước lượng user + assistant của mọi lượt (kể cả lượt recall), không cộng phần lịch sử lặp lại; lấy từ giá trị tích luỹ theo thread một lần ở cuối suite. Prompt tokens processed: tổng context thực sự dùng ở mọi lượt (profile + summary + recent + message hiện tại, mỗi thành phần đúng một lần mỗi lượt, lịch sử xử lý lại ở lượt sau được cộng lại). Compactions: tổng số lần compact ở mọi thread của suite, gồm cả thread recall. Memory growth: tổng kích thước `User.md` của các user sau suite trừ trước.

**Giao thức.** Mỗi suite chạy với `TemporaryDirectory` riêng, mỗi agent một thư mục state riêng, nên lần chạy sau bắt đầu sạch, không mang hồ sơ từ suite hoặc lần chạy trước. Mỗi conversation nạp vào một training thread riêng; ngay sau đó từng câu recall được hỏi trong một thread mới chưa có message nào; danh sách `expected_contains` chỉ dùng ở hàm chấm, không bao giờ truyền vào agent.

**Đối chiếu hai lần chạy.** Chạy `python lab/src/benchmark.py` hai lần liên tiếp cho hai bảng số giống hệt nhau (offline xác định + state sạch), diff bằng trống.

## Phân tích và test CP5

**Recall qua instance mới.** Advanced nhớ ở thread mới vì response được sinh từ `User.md` trên đĩa, không từ dict trên RAM; test restart trong autograder và `test_cross_session_recall` (test cá nhân) đều tạo lại instance rồi hỏi ở thread mới. Baseline recall = 0 ở mọi suite vì lịch sử keyed theo thread_id — cùng user đổi thread là mất, đúng hành vi đối chứng.

**Vì sao Advanced tốn prompt hơn ở hội thoại ngắn (Standard).** Standard chỉ có ~10 lượt mỗi conversation nên compaction hầu như không kích hoạt (3 lần); trong khi Advanced mang thêm profile (đọc lại mỗi lượt) và response dạng liệt kê fact (dài hơn ack của Baseline) được giữ trong recent và xử lý lại ở các lượt sau. Kết quả: prompt Advanced 31827 > Baseline 14416. Đây là chi phí của persistent memory khi chưa có ngữ cảnh dài để nén.

**Compact thay đổi gì ở thread dài (Stress).** 16 lượt dài ép compact 12 lần: Advanced chỉ xử lý 8610 prompt tokens so với 37707 của Baseline — rẻ hơn khoảng 4.4 lần — vì mỗi lượt chỉ nạp summary (~6 bullet ngắn) + 4 message gần nhất + profile thay vì toàn bộ lịch sử. Đổi lại, Advanced vẫn recall 1.0 vì các fact ổn định nằm trong profile, không phụ thuộc lịch sử bị nén.

**Memory growth.** Advanced: 370 bytes (Standard, nhiều lượt correction) và 325 bytes (Stress) — profile tăng chậm vì chỉ fact ổn định được ghi và file ghi đè thay vì append. Baseline = 0 đúng theo thiết kế. Rủi ro đã biết: nếu user nói chuyện rất lâu với nhiều fact mới, file có thể phình to — kiểm soát này chính là nội dung bonus B1 (confidence threshold) và B2 (memory decay) bên dưới.

**Hạn chế của phép đo.** Recall so khớp chuỗi: một response chứa cả giá trị cũ lẫn mới vẫn có thể đạt điểm; mình giảm rủi ro này bằng cách chỉ trả giá trị hiện tại của hồ sơ và test correction kiểm tra giá trị cũ **không được** xuất hiện. Quality heuristic đo hình thức, không đo đúng nghĩa. Token là ước lượng (4 ký tự/token), không phải hóa đơn API thật. Offline là mô phỏng xác định để kiểm chứng memory, không phải chất lượng LLM thật.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`, log ở `lab/results/pytest-student.txt`), mỗi test đều assert kết quả quan sát được:

1. `test_user_markdown_read_write_edit` — CRUD `User.md`: đọc file chưa tồn tại trả rỗng; ghi rồi đọc lại đúng; `edit_text` thay đúng một lần xuất hiện đầu; chuỗi không có → False và nội dung giữ nguyên; hai user không dùng chung file; `file_size` theo byte UTF-8; id nguy hiểm (`../../outside`, `C:/outside`, rỗng…) bị `ValueError`.
2. `test_compact_trigger` — 16 message dài: compactions ≥ 2, đúng counter theo context; recent giữ nguyên văn đúng thứ tự; summary **kế thừa fact từ lần compact đầu** ("hồng hạnh" vẫn còn trong summary sau nhiều lần nén); thread mới độc lập hoàn toàn (counter 0, summary rỗng).
3. `test_cross_session_recall` — Advanced: instance mới + thread mới vẫn nhớ tên/nơi ở/nghề; correction "không còn ở Huế, chuyển sang Đà Nẵng" phản ánh vào cả file hồ sơ lẫn response, giá trị cũ không xuất hiện. Baseline: nhớ trong cùng thread, quên ở thread mới, không tạo `User.md` (check trên state dir riêng của Baseline).
4. `test_compact_reduces_prompt_load_on_long_thread` — 30 lượt dài với ngưỡng compact thấp: Advanced compact > 0 lần, recent ≤ keep_messages, và `0 < advanced_prompt < baseline_prompt`; token của cả hai tăng theo lượt (không bỏ lượt).

**Lỗi đã tìm được và cách sửa.** Khi chạy benchmark thật lần đầu, stress recall chỉ đạt 0.833. Debug từng lượt cho thấy hai lỗi: (1) câu recall "Nhắc lại giúp mình tên và style trả lời mình thích…" (không có dấu `?`) bị extractor hiểu thành lời khẳng định và **ghi đè `name` trong hồ sơ** thành "style trả lời mình thích trong stress test này" — sửa bằng cách loại các câu chứa cụm yêu cầu truy xuất ("nhắc lại", "hỏi lại"…) ở tầng trích fact; (2) câu "mình đang ở Đà Nẵng… dù trước đó có nhắc Huế" chọn nhầm Huế làm nơi ở vì địa danh dương tính đứng sau được ưu tiên — sửa bằng cách coi "nhắc" là tín hiệu không-phải-fact trong cửa sổ nhìn lui. Sau sửa, chạy lại: autograder 27/27 pass và stress recall tăng 0.833 → 1.0 (bằng chứng: `lab/results/benchmark.txt`).

## Bonus và tự đánh giá

### Bonus B1 — Confidence threshold có tác dụng (+3)

**Thiết kế.** `extract_profile_updates_with_confidence` (trong `memory_store.py`) chấm mỗi fact một điểm tin cậy trong [0, 1] theo độ tường minh của mẫu ngữ pháp: tên và "đồ uống/món ăn yêu thích là X" = 1.0; "đang/vẫn/mình ở X", "làm nghề X" = 0.9; "thích/quan tâm X (kỹ thuật)" = 0.8; địa danh được nhắc trong mệnh đề fact nhưng không rõ vai trò nơi ở = 0.6. Mệnh đề có dấu hiệu đính chính ("thực ra", "giờ", "chuyển sang", "đổi sang") được tin ở mức 1.0. Mệnh đề suy đoán/tạm thời ("hình như", "có lẽ", "chắc là", "cân nhắc", "tạm thời"…) vẫn được trích nhưng bị nhân 0.4. `AdvancedAgent` chỉ ghi fact có điểm ≥ `config.confidence_threshold` (mặc định 0.7, chỉnh qua biến môi trường `PROFILE_CONFIDENCE_THRESHOLD`) vào `User.md`; câu suy đoán không tạo file, không ghi đè fact mạnh và không xuất hiện trong response recall. Nếu cùng một giá trị được nhắc lại nhiều lần trong một lượt, tin cậy lấy bằng chứng chắc nhất.

**Đối chứng trước/sau** (test chạy thật, log ở `lab/results/bonus-confidence.txt`, gồm 4 test trong `lab/tests/student/test_bonus.py`):

1. `test_confidence_scores_hedged_vs_direct_statements` — "Mình đang sống ở Huế." đạt tin cậy ≥ 0.7; "Hình như mình đang ở Nha Trang." bị đẩy xuống < 0.7 và bị loại khỏi API trích fact ổn định.
2. `test_confidence_threshold_gates_profile_writes` — ở ngưỡng 0.7: fact yếu **không tạo hồ sơ** (`memory_file_size == 0`); fact mạnh được ghi; fact yếu đến sau không ghi đè fact mạnh; recall ở thread mới chỉ trả giá trị đã xác nhận ("Huế", không "Nha Trang").
3. `test_lower_threshold_admits_weak_facts` — **so trước/sau cùng một câu suy đoán**: hạ `confidence_threshold` từ 0.7 xuống 0.3 thì "Hình như mình đang ở Nha Trang." được ghi vào `User.md` (hai agent chạy với hai thư mục state riêng để không lẫn hồ sơ).
4. `test_explicit_correction_stays_above_threshold` — đính chính tường minh ("Thực ra từ tuần này mình chuyển sang sống ở Đà Nẵng.") luôn vượt ngưỡng, correction vẫn hoạt động bình thường.

**Lợi ích/rủi ro.** Lợi ích: hồ sơ không bị nhiễu hóa bởi lời nói không chắc chắn của user, giảm nguy cơ fact sai lấn fact đúng; ngưỡng chỉnh được theo từng bài without sửa code. Rủi ro: ngưỡng đặt quá cao sẽ bỏ sót fact thật diễn đạt thiếu tự tin (ví dụ 0.9×0.4 = 0.36 với câu "hình như" — chỉ vào được hồ sơ khi hạ ngưỡng ≤ 0.36); điểm tin cậy là heuristic dựa trên mẫu câu, không phải xác suất của một LLM thật.

### Bonus B2 — Memory decay có kiểm soát (+3)

**Thiết kế.** Đồng hồ decay là **số lần hồ sơ thay đổi** (`epoch`, lưu trong file metadata `decay.json` cạnh `User.md`) — hoàn toàn xác định, không phụ thuộc thời gian thực nên chạy offline lặp lại được. Mỗi lần fact được nhắc lại (kể cả cùng giá trị) là một lần **củng cố**: mốc `last_reinforced` quay về epoch hiện tại. Độ mạnh của fact = `decay_factor^age` với `decay_factor = 0.85` (`age` = số epoch kể từ lần củng cố cuối). Khi strength < `decay_floor` (mặc định 0.25), fact không bị xóa mà chuyển xuống mục "## Fact mờ theo thời gian (memory decay)" trong `User.md` — mục này **vẫn được parse và dùng khi recall**. Hai tham số là tham số khởi tạo `AdvancedAgent(…, decay_factor, decay_floor)`.

**Tác động đến recall và nguy cơ quên fact còn đúng** (test chạy thật, log ở `lab/results/bonus-decay.txt`):

1. `test_memory_decay_fades_unreinforced_fact_but_keeps_recall` — fact "Thú cưng: corgi tên Bơ" không được nhắc lại trong ≥ 9 epoch: strength xác định = 0.85^age < 0.25, chuyển xuống vùng fact mờ, **nhưng recall ở thread mới vẫn trả đúng "corgi"**. Đây cũng là hiện tượng quan sát được trong benchmark thật: fact "Tên: DũngCT" chỉ được nói ở conv-01, sau 11 epoch strength còn 0.197 nên nằm ở vùng mờ — recall chuẩn vẫn đạt 1.0 vì thiết kế archive-not-delete.
2. `test_memory_decay_reinforcement_keeps_fresh_fact` — yếu tố tần suất: fact được nhắc lại định kỳ (mỗi 3 epoch) luôn strength 1.0, không bao giờ rơi vào vùng mờ.
3. `test_memory_decay_aggressive_floor_shows_forgotten_true_fact_risk` — **nguy cơ được minh họa có kiểm soát**: đặt `decay_floor = 0.95` (hào phóng) thì fact corgi *còn đúng* bị đưa vào vùng mờ chỉ sau 1 epoch chỉ vì lâu không nhắc. Nếu chính sách là XÓA fact mờ (thay vì lưu trữ) thì recall sẽ mất fact thật — đây là lý do mình chọn archive-not-delete: đánh đổi thêm vài chục byte hồ sơ lấy đúng đắn của recall.

**Lợi ích/rủi ro.** Lợi ích: phân biệt fact "đang sống" (được củng cố) với fact "từng nói một lần", tạo nền cho việc ưu tiên ngữ cảnh; hành vi xác định, tái hiện được. Rủi ro: ngưỡng floor đặt sai có thể đẩy fact còn đúng ra vùng mờ (test 3), và metadata `decay.json` là thêm một file runtime phải giữ nhất quán với `User.md` (đã xử lý: reinforcement được lưu cả khi nội dung file không đổi). Benchmark giữ recall 1.0 ở cả hai suite sau khi bật decay; riêng Standard, prompt tăng nhẹ (31827 → 32448) và memory growth tăng (370 → 417 bytes) do vùng fact mờ thêm header vào `User.md`.

### Bonus B3 — Live mode với provider config (+4)

**Thiết kế.** Live mode bật hoàn toàn qua provider config đọc từ `.env`: đặt `LLM_PROVIDER` (và key tương ứng) mà không có `LAB_FORCE_OFFLINE=1` thì `LabConfig.live_mode = True` (config.py đã cho sẵn, mình không sửa file khóa). Cả hai agent dựng chat model thật trong `__init__` qua helper có sẵn `build_chat_model(self.config.model)` (model_provider.py) nên chạy được với cả 6 provider (openai, custom, gemini, anthropic, ollama, openrouter) mà không cần đổi code; khi offline (mặc định hoặc `force_offline=True`), `langchain_agent = None` và mọi phần bắt buộc chạy heuristic xác định như trước — **người chấm không cần API key để chạy core**. `reply()` route sang `_reply_live` khi model thật tồn tại. Mình không dùng `create_agent` + `InMemorySaver` hay middleware: toàn bộ memory layer (profile, compact, decay) đã nằm trong agent, nên live chỉ cần chat model thô và tự ghép prompt — dùng create_agent sẽ trùng lặp memory và mất quyền kiểm soát việc ghi hồ sơ. `_reply_live` của Advanced giữ nguyên đủ 5 bước của luồng offline (trích fact → User.md, append compact, đo prompt context, sinh response, append assistant + counter), chỉ thay bước sinh response bằng `model.invoke`; prompt LLM gồm đúng 3 nguồn memory (profile + summary + recent). Bộ đếm token dùng cùng `estimate_tokens` ở cả hai chế độ để so sánh công bằng; usage thật do provider báo về được ghi riêng vào `provider_usage` trong kết quả. Import `langchain_core` nằm trong `_reply_live` nên chế độ offline không cần cài SDK (core test vẫn pass khi chưa cài).

**Test live không cần mạng** (log ở `lab/results/bonus-live-stub.txt`, 3 test trong `lab/tests/student/test_bonus.py`): dùng stub chat model (monkeypatch `build_chat_model`) để kiểm tra wiring mà không gọi API: (1) `test_live_mode_stays_dormant_offline` — mặc định và khi bị ép offline, live KHÔNG bật, `langchain_agent is None`, reply vẫn `mode: "offline"`; (2) baseline live nạp system + lịch sử thread + message mới vào prompt của model và counter chạy cùng thước đo offline; (3) advanced live vẫn ghi profile/compact như offline và prompt của model chứa profile + recent. `pytest.importorskip("langchain_core")` giữ suite chạy được cả khi SDK chưa cài.

**Demo offline/live thật** (log ở `lab/results/bonus-live.txt`, provider openai / model gpt-4o-mini): script chạy 2 lượt học (thread `learn`) + 2 lượt recall ở thread mới trống (thread `recall`) cho cả hai agent ở cả hai chế độ. Kết quả quan sát được trong log: Advanced live recall đúng cả 4 fact qua `User.md` dù thread recall chưa có message nào ("Bạn tên là Hồng Hạnh, sống ở Đà Nẵng và làm nghề data analyst." và "Bạn thích uống cà phê muối."); Baseline live không nhớ xuyên phiên vì không có persistent memory — đúng hành vi đối chứng, giống offline. Offline xác định và lặp lại được; live trả lời tự nhiên hơn nhưng **không xác định** (chạy lại có thể cho câu chữ khác) và tốn token thật — usage thật mỗi lượt được ghi trong log (ví dụ lượt học đầu của Advanced live: input=112, output=25 tokens).

**Chi phí/rủi ro của live mode.** (1) Chi phí API: mỗi lượt là một lời gọi trả tiền theo token (usage thật trong log; với gpt-4o-mini đơn giá thấp nhưng vẫn cộng dồn theo lượt và độ dài profile). (2) Không xác định: response LLM thay đổi giữa các lần chạy, nên số liệu benchmark tuyệt đối chỉ đáng tin ở chế độ offline; log live chỉ để minh họa hành vi. (3) Secret: key nằm trong `.env` ở gốc repo, `.env` không commit (theo hướng dẫn env.example); log demo chỉ in tên provider/model, không in key hay biến môi trường. (4) Lỗi mạng/rate limit có thể xảy ra ở live — core luôn có chế độ offline dự phòng và benchmark/test mặc định chạy offline.

**Script tái hiện demo live** (chạy sau khi đã có `.env` + `requirements-live.txt`; script không in key):

```python
# live_demo.py — đặt ở gốc repo, chạy: .venv/bin/python live_demo.py 2>&1 | tee lab/results/bonus-live.txt
import sys, tempfile
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "lab/src"))
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config

TURNS = [
    ("learn", "Mình tên là Hồng Hạnh, đang sống ở Đà Nẵng và làm data analyst."),
    ("learn", "Đồ uống yêu thích của mình là cà phê muối."),
    ("recall", "Mình tên gì, sống ở đâu và làm nghề gì?"),
    ("recall", "Mình thích uống gì?"),
]

def usage_summary(result):
    usage = result.get("provider_usage")
    if isinstance(usage, dict) and "input_tokens" in usage:
        return f" | provider usage: input={usage.get('input_tokens')} output={usage.get('output_tokens')}"
    return ""

def run(agent_cls, agent_label, base_config, mode, tmp):
    config = replace(base_config, state_dir=tmp / f"{agent_label}-{mode}")
    agent = agent_cls(config, force_offline=(mode == "offline"))
    print(f"\n=== {agent_label} — chế độ {mode.upper()} ===")
    for thread, message in TURNS:
        result = agent.reply("hanh", thread, message)
        print(f"[{thread}] {message}")
        print(f"  -> [{result['mode']}] {result['response']}{usage_summary(result)}")
    threads = {thread for thread, _ in TURNS}
    print(f"  token_usage(các thread) = {sum(agent.token_usage(t) for t in threads)}")
    print(f"  prompt_token_usage      = {sum(agent.prompt_token_usage(t) for t in threads)}")
    print(f"  memory_file_size        = {agent.memory_file_size('hanh')}")
    print(f"  compaction_count        = {sum(agent.compaction_count(t) for t in threads)}")

config = load_config()
print(f"Provider: {config.model.provider} | model: {config.model.model_name} | live_mode: {config.live_mode}")
with tempfile.TemporaryDirectory() as tmp_name:
    for mode in ("offline", "live"):
        run(BaselineAgent, "Baseline", config, mode, Path(tmp_name))
        run(AdvancedAgent, "Advanced", config, mode, Path(tmp_name))
```

**Tổng hợp tự chấm bonus:**

| Mã | Nội dung | Tự chấm | Lý do |
|---|---|---:|---|
| B1 | Confidence threshold có tác dụng | 3/3 | Có scorer tin cậy, gate theo config, case thấp/cao và so trước/sau bằng test chạy thật; không chỉ khai một biến config |
| B2 | Memory decay có kiểm soát | 3/3 | Đồng hồ epoch xác định, test củng cố/tần suất, minh họa cả nguy cơ quên fact đúng; recall benchmark giữ 1.0 |
| B3 | Live mode với provider config | 4/4 | Dùng `build_chat_model` cho 6 provider qua `.env`; log live đã bỏ secret; demo so offline/live cùng 3 lớp memory; core vẫn chạy offline không cần key |
| | **Tổng bonus** | **+10/10** | |

Tự chấm theo rubric (bản đánh giá của mình, chờ TA đối chiếu):

| Mã | Nội dung | Tự chấm | Lý do |
|---|---|---:|---|
| C1 | Estimator ổn định | 5/5 | Dùng chung hai agent + benchmark, 0 cho rỗng, int dương |
| C2 | CRUD hồ sơ + đường dẫn | 10/10 | Đọc/ghi/edit đúng, chặn path traversal, tách user |
| C3 | Compact có tác dụng | 15/15 | Giữ recent, summary kế thừa, counter đúng, giảm prompt ở thread dài |
| C4 | Baseline + counter | 10/10 | Nhớ cùng thread / quên thread mới, không tạo User.md, token đủ lượt |
| C5 | Persistent recall | 15/15 | Đọc lại sau instance mới, prompt gồm profile + summary + recent |
| C6 | Correction, nhiễu, tách user | 10/10 | Fact mới đè cũ; bỏ câu hỏi/đùa/nơi họp; hồ sơ tách user |
| C7 | Định nghĩa chỉ số | 10/10 | Recall 0/0.5/1, quality 0–5 có công thức, đủ 6 cột, cùng estimator |
| C8 | Giao thức benchmark | 10/10 | Recall thread riêng, tính cả recall, state sạch, 2 lần chạy trùng nhau |
| C9 | Test cá nhân | 5/5 | 4 test, assertion quan sát được, có case ngoài dataset (path traversal, edit không tìm thấy) |
| C10 | Báo cáo + bằng chứng | 10/10 | Đúng tên, hai bảng, trade-off, giới hạn heuristic, khai báo AI |
| | **Tổng bắt buộc** | **100/100** | |

Phần còn thiếu: link repo/commit sẽ điền khi push.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** sử dụng trợ lý AI (Mistral Vibe) để được gợi ý triển khai code cho `memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`, viết test cá nhân, bonus B1 (confidence threshold), B2 (memory decay), B3 (live mode), và soạn bản đầu báo cáo. Mình tự kiểm chứng bằng cách chạy toàn bộ autograder, test cá nhân và benchmark hai lần; tự đọc lại code để giải thích được từng quyết định (định nghĩa chỉ số, thứ tự luồng một lượt, quy tắc loại nhiễu, cách chấm tin cậy, đồng hồ decay, cách nối live mode qua provider config) như trình bày ở các mục trên.
- **Nguồn tham khảo:** tài liệu đề bài trong repo (`docs/contracts.md`, `docs/student_guide.md`, `docs/RUBRIC.md`), helper cho sẵn `vi_text.py`, dataset trong `lab/raw-data/`.
- **Khó khăn:** khó nhất là phân biệt câu hỏi truy xuất (không ghi hồ sơ) với lời khẳng định fact, và xử lý correction khi địa danh cũ được "nhắc lại" trong cùng câu với địa danh mới; hai lỗi này được mô tả kèm cách sửa ở mục CP5.
