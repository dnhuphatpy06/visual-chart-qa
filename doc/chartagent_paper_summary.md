# Tổng hợp nghiên cứu: ChartAgent — ACL 2026

Tài liệu này tóm lược toàn diện bài báo **ChartAgent: A Multimodal Agent for Visually Grounded Reasoning in Complex Chart Question Answering** nhằm đồng bộ cơ sở tri thức cho nhóm nghiên cứu.

- **Tác giả:** Rachneet Kaur, Nishan Srishankar, Zhen Zeng, Sumitra Ganesh — J.P. Morgan AI Research
- **Công bố:** Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics, ACL 2026, Volume 1: Long Papers, trang 18488–18555
- **Tài liệu gốc:** `2026.acl-long.843.pdf`

---

## 1. Tổng quan, Động lực và Đóng góp chính

### 1.1. Bối cảnh và vấn đề nghiên cứu

Chart Visual Question Answering là bài toán hỏi đáp ngôn ngữ tự nhiên dựa trên ảnh biểu đồ, giữ vai trò quan trọng trong tài chính, khoa học và phân tích dữ liệu. Mặc dù các Multimodal Large Language Models hiện đại đạt kết quả ấn tượng trên nhiều tác vụ thị giác tổng quát, hiệu năng của chúng suy giảm nghiêm trọng khi gặp Unannotated Charts — nhóm biểu đồ không hiển thị trực tiếp giá trị số trên các thành phần đồ họa.

- Trên **Annotated Charts**, giá trị số được in sẵn cạnh cột, miếng tròn hoặc đường biểu diễn, cho phép MLLM khai thác các lối tắt văn bản thông qua OCR để trả lời chính xác.
- Trên **Unannotated Charts**, hệ thống buộc phải suy luận số liệu trực tiếp từ hình học của biểu đồ như chiều cao cột, tỉ lệ diện tích hoặc vị trí gióng theo trục. Đây là điểm yếu cố hữu về năng lực Visual Grounding của cả các MLLM thương mại lẫn mã nguồn mở.

Ví dụ minh họa tại Hình 1 của bài báo cho thấy sự khác biệt rõ rệt khi hỏi tỉ lệ phần trăm của hạng mục `PC` trên một biểu đồ không ghi số với đáp án đúng là `40%`: GPT-4o ở chế độ Zero-shot dự đoán `25%`, GPT-4o kèm Chain-of-Thought dự đoán `30%`, trong khi ChartAgent thực hiện chuỗi thao tác trực quan gồm khoanh vùng legend, trích xuất mã màu `RGB 187, 59, 40`, đếm tổng `874` phần tử và `350` phần tử thuộc `PC`, từ đó tính ra `40.05%`.

### 1.2. Ý tưởng cốt lõi

Lấy cảm hứng từ chiến lược nhận thức của con người khi đọc biểu đồ — bao gồm đối chiếu chú giải, gióng đường lên trục và khoanh vùng ước lượng tỉ lệ — nhóm tác giả đề xuất **ChartAgent**. Thay vì suy luận thuần văn bản kiểu Textual Chain-of-Thought hay tinh chỉnh trọng số MLLM, ChartAgent vận hành một vòng lặp agent đa bước trực tiếp trên miền không gian của ảnh biểu đồ. Ở mỗi bước, agent phân rã câu hỏi thành các tác vụ con về nhận diện thị giác hoặc tính toán, gọi công cụ chuyên biệt xử lý ảnh, sau đó tự quan sát ảnh kết quả trung gian để kiểm chứng và hiệu chỉnh chiến lược.

### 1.3. Bốn đóng góp chính

1. **Khung Multimodal Agent chuyên biệt cho biểu đồ:** Đề xuất một trong những hệ thống đầu tiên kết hợp MLLM với công cụ thị giác miền biểu đồ nhằm thực hiện Visually Grounded Reasoning cho Chart VQA.
2. **Thư viện công cụ dạng module tích hợp Visual Self-Verification:** Xây dựng bộ 16 công cụ bao phủ hơn 40 loại biểu đồ, tạo ra các hình ảnh trực quan trung gian cho phép agent tự kiểm tra độ tin cậy và điều chỉnh hành động mà không cần luật cứng.
3. **Hiệu năng vượt trội chuẩn State-of-the-Art:** Vượt qua hơn 40 mô hình đối chứng trên hai tập dữ liệu ChartBench và ChartX, đạt mức tăng tuyệt đối tới `+16.07%` tổng thể và `+17.31%` trên nhóm Unannotated Charts.
4. **Phân tích thực nghiệm toàn diện và kiến trúc Plug-and-Play:** Chứng minh tính tổng quát qua nhiều loại biểu đồ, nhiều cấp độ khó về thị giác và suy luận, khả năng gắn linh hoạt lên nhiều Base MLLM khác nhau, đồng thời hệ thống hóa các dạng lỗi đặc trưng.

---

## 2. Các hướng tiếp cận liên quan

Bài báo tổng hợp các nghiên cứu tiền nhiệm theo ba trụ cột chính nhằm định vị khoảng trống nghiên cứu của ChartAgent.

### 2.1. Các hướng tiếp cận trong Chart VQA

Quá trình phát triển của các bộ dữ liệu Chart VQA đi từ dữ liệu tổng hợp đơn giản như FigureQA và DVQA, sang biểu đồ thực tế nhưng thiên về Annotated Charts như PlotQA, ChartQA và EvoChart, và gần đây tiến tới các benchmark giàu Unannotated Charts cùng câu hỏi tính toán phức tạp như ChartBench, ChartX và CharXiv. Tương ứng, các phương pháp giải quyết trước ChartAgent chia thành ba nhóm:

1. **Thị giác máy tính kết hợp luật viết tay:** Tiêu biểu là ChartOCR sử dụng phát hiện điểm đặc trưng kết hợp luật giải mã riêng cho từng loại biểu đồ. Hướng này đạt độ chính xác tốt trên mẫu quen thuộc nhưng thiếu linh hoạt và khó mở rộng sang nhiều dạng biểu đồ mới.
2. **Chuyển đổi biểu đồ sang bảng dữ liệu:** Tiêu biểu là DePlot, OneChart và UniChart, thực hiện trích xuất bảng số liệu từ ảnh trước khi đưa qua LLM suy luận. Nhược điểm là sai số tích lũy nặng ở bước trích bảng khi gặp biểu đồ không ghi số hoặc bố cục phức tạp.
3. **Tinh chỉnh MLLM chuyên biệt cho biểu đồ:** Tiêu biểu là TinyChart, ChartLLaMA, ChartGemma, ChartInstruct và ChartVLM, áp dụng Instruction Tuning và căn chỉnh ảnh–văn bản. Tuy nhiên, thực nghiệm cho thấy nhóm mô hình này vẫn phụ thuộc mạnh vào OCR và suy giảm hiệu năng đáng kể trên Unannotated Charts.

### 2.2. MLLM đa năng và kỹ thuật Visual Grounding

Các MLLM đa năng như GPT-4, GPT-4o, Gemini, LLaVA và Visual CoT sở hữu khả năng suy luận ngôn ngữ mạnh nhưng hạn chế khi đo đạc giá trị định lượng chi tiết trên ảnh. Để khắc phục, cộng đồng nghiên cứu phát triển hai hướng bổ trợ:

- **Kết hợp công cụ theo kế hoạch cố định:** Visual ChatGPT, MM-ReAct, ViperGPT và VisProg cho phép LLM sinh mã gọi chuỗi công cụ thị giác. Điểm yếu của ViperGPT và VisProg là kế hoạch thực thi cố định một chiều, không thể quan sát lỗi ở bước trung gian để tự sửa đổi.
- **Visual Prompting và suy luận trực quan lặp:** Set-of-Marks bổ sung khung định vị và nhãn số trực tiếp lên ảnh giúp MLLM tham chiếu chính xác đối tượng; Visual Sketchpad đưa hình ảnh trung gian trở lại vòng lặp suy luận để tinh chỉnh kế hoạch động. ChartAgent kế thừa trực tiếp tinh thần của hai kỹ thuật này và thiết kế riêng cho miền biểu đồ.

### 2.3. Các khung Agent đa phương thức

Khung ReAct chuẩn hóa quá trình tương tác của LLM thành chu trình lặp Thought, Action và Observation, được triển khai rộng rãi qua các nền tảng như AutoGen, LangChain, LangGraph, CrewAI và AutoGPT. Agent đa phương thức đã chứng minh hiệu quả trong kỹ nghệ phần mềm, robot và điều hướng giao diện người dùng, nhưng lĩnh vực Chart VQA vẫn thiếu một khung agent tích hợp các công cụ cảm nhận trục, màu sắc và hình học chuyên sâu.

### 2.4. So sánh định vị các hướng tiếp cận

| Hướng tiếp cận | Đại diện tiêu biểu | Ưu điểm chính | Hạn chế còn tồn tại |
|---|---|---|---|
| CV và luật viết tay | ChartOCR | Chính xác trên mẫu biểu đồ chuẩn hóa | Cứng nhắc, khó mở rộng sang nhiều dạng biểu đồ |
| Chart-to-Table | DePlot, OneChart | Tách biệt trích xuất dữ liệu và suy luận | Sai số dây chuyền cao trên Unannotated Charts |
| MLLM đa năng và Fine-tune | GPT-4o, TinyChart, ChartGemma | Hiệu năng cao trên Annotated Charts | Phụ thuộc OCR, kém chính xác khi thiếu nhãn số |
| Visual Programming cố định | ViperGPT, VisProg | Khai thác được các công cụ thị giác ngoài | Không có cơ chế phản hồi và tự sửa lỗi trung gian |
| **ChartAgent** | **MLLM + ReAct + Chart Tools** | **Đo trực tiếp trên ảnh, tự kiểm chứng trực quan, hỗ trợ 40+ loại biểu đồ** | **Độ trễ suy luận và chi phí gọi API cao hơn MLLM đơn lẻ** |

---

## 3. Kiến trúc và Cơ chế hoạt động của ChartAgent

ChartAgent được triển khai trên nền tảng AutoGen 0.2.26, vận hành trong môi trường thực thi Python tương tự Jupyter Notebook với bốn thành phần phối hợp chặt chẽ.

### 3.1. Orchestrator, trích xuất Metadata và Smart Routing

Khi tiếp nhận cặp ảnh biểu đồ và câu hỏi, một MLLM điều phối — mặc định là GPT-4o — trích xuất cấu trúc JSON chứa Chart Metadata gồm loại biểu đồ, tiêu đề, danh sách chú giải, tên trục, các mốc giá trị trên trục, trạng thái annotated hay unannotated và mô tả trực quan ngắn gọn. Trên tập kiểm chứng lấy mẫu đều, bước phân loại trạng thái annotation đạt độ chính xác `100%`.

Từ metadata này, cơ chế **Smart Routing** phân luồng xử lý nhằm cân bằng giữa độ chính xác và chi phí tính toán:
- Với **Annotated Charts** hoặc câu hỏi định tính không đòi hỏi đo số liệu chính xác, hệ thống chuyển thẳng yêu cầu cho Base MLLM trả lời.
- Với **Unannotated Charts** kèm câu hỏi **Numeric QA**, hệ thống kích hoạt vòng lặp ReAct đầy đủ của ChartAgent.

### 3.2. Truy xuất ví dụ Few-shot ICL theo loại biểu đồ

Dựa trên loại biểu đồ xác định ở bước trích xuất metadata, hệ thống truy xuất từ 1 đến 2 ví dụ Few-shot ICL phù hợp. Mỗi ví dụ là một chuỗi hành động ReAct hoàn chỉnh đã giải đúng mẫu câu hỏi cùng loại biểu đồ. Nếu gặp dạng biểu đồ chưa có ví dụ trong kho, hệ thống bỏ qua bước chèn ICL và vận hành theo hướng Zero-shot.

### 3.3. Thư viện 16 công cụ thị giác chuyên cho biểu đồ

Thay vì xây dựng công cụ rời rạc cho từng biến thể nhỏ, ChartAgent thiết kế 16 hàm Python xoay quanh các phần tử nguyên thủy của biểu đồ, chia làm hai nhóm để dễ dàng lắp ghép trên hơn 40 loại biểu đồ, kể cả biểu đồ kết hợp.

**Nhóm 1 — 7 Universal Tools áp dụng cho mọi loại biểu đồ:**

| Tên công cụ | Chức năng chính | Mô hình nền tảng |
|---|---|---|
| `annotate_legend` | Định vị vùng chú giải, cắt ảnh và đánh số thứ tự từng mục | Tesseract OCR, EasyOCR |
| `get_marker_rgb` | Trích xuất mã màu RGB đại diện của mục chú giải theo số nhãn hoặc văn bản | Xử lý ảnh thuần CPU |
| `clean_chart_image` | Xóa tiêu đề và chú giải để tránh gây nhiễu cho bước OCR hoặc phân đoạn | OCR và xử lý ảnh |
| `segment_and_mark` | Phân đoạn các thành phần biểu đồ, lọc bỏ mask nhỏ, trùng lặp, nền và vẽ nhãn số | Segment Anything ViT-H |
| `axis_localizer` | Định vị trục `x`, `y` hoặc `right_y`, đọc các mốc số và ánh xạ sang tọa độ pixel | Tesseract OCR, EasyOCR |
| `interpolate_pixel_to_value` | Nội suy tuyến tính từ tọa độ pixel sang giá trị số thực trên trục | Tính toán số học CPU |
| `arithmetic` | Thực hiện các phép tính cộng, trừ, nhân, chia, phần trăm và tỉ lệ | Tính toán số học CPU |

**Nhóm 2 — 9 Chart-specific Tools chuyên biệt theo họ biểu đồ:**

| Họ biểu đồ | Tên công cụ | Chức năng chính |
|---|---|---|
| Pie và Treemap | `compute_segment_area` | Tính diện tích vùng theo số điểm rời rạc, số pixel theo màu RGB hoặc theo chỉ số mask SAM |
| Bar và Combination | `get_bar` | Xác định bounding box của thanh cột khớp màu RGB và nhãn trục thông qua SAM và OCR |
| Bar và Combination | `compute_bar_height` | Quy đổi tọa độ pixel của thanh cột sang giá trị chiều cao hoặc chiều dài theo trục |
| Box Plot | `get_boxplot` | Lọc các đoạn hộp theo màu sắc, nhãn trục hoặc chỉ số mask cho cả hướng ngang và dọc |
| Box Plot | `compute_boxplot_entity` | Tính các đại lượng thống kê gồm min, max, median, Q1, Q3, range và IQR theo trục |
| Line, Area, Scatter, Combination | `get_edgepoints` | Quét vuông góc từ tâm nhãn trục để xác định tọa độ điểm biên hoặc điểm dữ liệu trên đường |
| Radial Bar | `get_radial` | Trích xuất tọa độ đoạn thanh tròn mục tiêu theo lọc màu hoặc mask SAM |
| Radial Bar | `analyze_radial_geometry` | Xác định tâm biểu đồ, vòng tròn ngoài cùng đại diện giá trị cực đại và bán kính mục tiêu |
| Radial Bar | `estimate_radial_value` | Quy đổi tỉ lệ bán kính sang giá trị số dựa trên giá trị tham chiếu vòng ngoài |

Về mô hình thị giác nền tảng, công cụ phân đoạn sử dụng **Segment Anything Model v1 kiến trúc ViT-H** với `641M` tham số và kích thước `2.56 GB`. Công cụ nhận dạng văn bản dùng **Tesseract OCR** làm mặc định nhờ tốc độ nhanh và tự động chuyển sang **EasyOCR** gồm mạng dò chữ CRAFT `138M` tham số kết hợp CRNN `83M` tham số làm phương án dự phòng trên ảnh nhiễu hoặc khó đọc.

### 3.4. Vòng lặp ReAct, Visual Self-Verification và cơ chế Fallback

Agent thực thi tối đa `15` vòng lặp cho mỗi câu hỏi, tuy nhiên thực tế trung bình chỉ tiêu tốn từ `5` đến `7` bước gọi mô hình. Mỗi bước diễn ra theo ba pha:

1. **Thought:** Đánh giá trạng thái đa phương thức hiện tại để xác định mục tiêu con kế tiếp.
2. **Action:** Sinh mã Python gọi một công cụ trong thư viện xử lý ảnh biểu đồ.
3. **Observation và Visual Self-Verification:** Công cụ trả về đồng thời giá trị có cấu trúc và ảnh trực quan có lớp phủ đánh dấu. Agent tự quan sát ảnh trung gian này để đánh giá tính hợp lệ mà không dùng ngưỡng heuristic cứng. Nếu phát hiện lỗi như cắt thiếu vùng, lệch màu, chiều cao âm hoặc số mâu thuẫn trục, agent chủ động chỉnh tham số hoặc đổi công cụ ở bước kế tiếp.

Trong trường hợp kết quả từ công cụ vẫn không đáng tin cậy sau nhiều bước thử, cơ chế **Fallback** được kích hoạt để quay về hỏi trực tiếp Base MLLM, tránh lan truyền sai số từ công cụ lỗi sang đáp án cuối.

### 3.5. Quy trình minh họa thực tế

Với bài toán tìm nhiệt độ trung bình của `Ohio` trong tháng `Aug` trên biểu đồ cột chồng không ghi số:
1. Gọi `annotate_legend` để cắt và đánh số bảng chú giải, xác định `Ohio` ứng với ô số `3`.
2. Gọi `get_marker_rgb` tại nhãn `3` để thu được mã màu vàng `RGB 251, 188, 6`.
3. Gọi `get_bar` với bộ lọc màu vàng và nhãn trục `Aug` để cô lập đúng đoạn cột của `Ohio` tại tháng 8.
4. Gọi `compute_bar_height` để nội suy tọa độ pixel cạnh trên `87.3` trừ cạnh dưới `49.8`, thu được kết quả cuối cùng là `37.5`.

---

## 4. Thiết lập thực nghiệm

### 4.1. Bộ dữ liệu đánh giá

Bài báo đánh giá hệ thống trên hai benchmark chuẩn có tỉ trọng Unannotated Charts và câu hỏi định lượng cao:

| Tiêu chí | ChartBench | ChartX |
|---|---|---|
| Nguồn gốc | Xu et al., 2023 | Xia et al., 2024 |
| Quy mô đánh giá | 3,800 cặp ảnh–QA từ 1,900 ảnh | 1,152 cặp ảnh–QA |
| Đa dạng biểu đồ | 9 nhóm chính, 38 dạng phụ sau khi loại 4 dạng lỗi nhãn | 18 loại gồm cả treemap, heatmap, candlestick, 3D bar, radar |
| Tỉ lệ Unannotated Charts | 76.2% | 61.7% |
| Tỉ lệ Numeric QA | 96.7%, phần còn lại là Relationship QA | 71.9%, phần còn lại là Value Comparison và Global Perception QA |
| Đặc điểm độ khó | Tập trung đọc giá trị chính xác trên đa dạng loại biểu đồ | Câu hỏi mở cần lọc nhiều mục, nhiều ảnh bị che khuất, nhiều trục Y và lưới trùng màu |

Nhóm tác giả chủ động không đánh giá trên ChartQA của Masry et al., 2022 do phần lớn biểu đồ thuộc dạng Annotated Charts mà MLLM hiện tại đã vượt mốc `85%` nhờ OCR, và cũng không chọn CharXiv do chỉ khoảng `20%` mẫu thuộc nhóm Numeric QA trên Unannotated Charts.

### 4.2. Các mô hình đối chứng

ChartAgent được so sánh với tổng cộng **42 mô hình đối chứng** thuộc bốn nhóm:
- **4 MLLM thương mại:** GPT-4o, GPT-4o-mini, Claude 3 Haiku và Gemini 1.5.
- **19 MLLM mã nguồn mở đa năng:** Qwen2-VL, Phi-3 Vision, LLaMA-3.2, DeepSeek-VL2, InternVL3, Pixtral, các phiên bản LLaVA, CogVLM, CogAgent, DocOwl1.5, mPLUG-Owl3, SmolVLM, SPHINX-V, VisualGLM, BLIP-2 và InstructBLIP.
- **9 mô hình chuyên biệt cho biểu đồ:** ChartGemma, ChartInstruct, ChartLLaMA, ChartVLM, DePlot, MatCha, OneChart, TinyChart và UniChart.
- **10 mô hình mới cùng thời:** GPT-5, GPT-5-mini, GPT-4.1, GPT-o3, o4-mini, Gemini 2.0 Flash, Claude 3.7 Sonnet, Claude 3.5 Sonnet, Claude 3.5 Haiku và Mistral, được kiểm thử thêm trên một tập dữ liệu mới xây dựng nhằm ngăn ngừa Data Leakage.

Mọi mô hình đối chứng đều được đánh giá ở cả hai chế độ Zero-shot và Chain-of-Thought, lấy điểm cao hơn làm kết quả báo cáo, với `temperature = 0.0` và `seed = 42`. Các mô hình xuất bảng dữ liệu như DePlot và OneChart được ghép thêm một bước gọi GPT-4o Zero-shot để trích câu trả lời cuối. Toàn bộ thí nghiệm chạy trên máy chủ Linux AWS `g4dn.xlarge` trang bị một GPU **NVIDIA T4 16 GB VRAM**.

### 4.3. Độ đo và quy trình chấm điểm hai bước

Độ đo chính là **Accuracy** tính theo quy trình hai bước thay vì dùng LLM-as-a-Judge chấm trực tiếp, vì LLM dễ thiếu nhất quán khi áp dụng ngưỡng sai số toán học:
1. **Chuẩn hóa phản hồi bằng GPT-4o:** Loại bỏ ký hiệu đơn vị như `$`, `%`, dấu phẩy ngăn cách hàng nghìn, quy đổi thang đo như `4K` sang `4000` hay `2 days` sang `48`, và chuyển chữ số thành dạng số. Kết quả kiểm tra thủ công trên 100 mẫu mỗi tập xác nhận độ chính xác của bước chuẩn hóa đạt trên `97%`.
2. **Đánh giá đúng sai:** Với câu trả lời dạng số, áp dụng ngưỡng sai số tương đối tối đa `5%` theo chuẩn chung của cộng đồng Chart VQA, đồng thời khảo sát bổ sung ở sáu ngưỡng `0.1%`, `1%`, `3%`, `5%`, `10%` và `15%`. Với câu trả lời dạng văn bản, áp dụng so khớp chuỗi chính xác sau chuẩn hóa.

---

## 5. Kết quả thực nghiệm và Phân tích sâu

### 5.1. So sánh hiệu năng tổng thể

Bảng dưới tóm lược kết quả của ChartAgent so với các nhóm mô hình tiêu biểu nhất trên ChartBench và ChartX:

| Mô hình | ChartBench — Annotated | ChartBench — Unannotated | ChartBench — Numeric QA | ChartBench — Tổng thể | ChartX — Unannotated | ChartX — Numeric QA | ChartX — Tổng thể |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-4o | 94.33% | 36.15% | 52.50% | 54.53% | 39.44% | 52.05% | 56.86% |
| Phi-3 Vision | 86.92% | 40.77% | 55.89% | 55.32% | 41.69% | 41.06% | 48.70% |
| Qwen2-VL | 78.42% | 43.50% | 52.94% | 54.53% | 42.96% | 51.81% | 55.73% |
| LLaMA-3.2 | 87.58% | 36.38% | 52.22% | 52.11% | 39.86% | 50.36% | 54.69% |
| TinyChart | 77.33% | 32.77% | 47.86% | 46.84% | 33.38% | 36.11% | 42.45% |
| DePlot | 70.08% | 28.15% | 39.33% | 41.39% | 34.51% | 41.30% | 44.53% |
| **ChartAgent** | **94.33%** | **60.81%** | **70.91%** | **71.39%** | **44.16%** | **55.93%** | **59.69%** |

- Trên **ChartBench**, ChartAgent vượt mô hình xếp thứ hai là Phi-3 Vision tới `+16.07%` tổng thể, vượt Qwen2-VL `+17.31%` trên Unannotated Charts và vượt chính GPT-4o gốc gần `+25%` ở phân khúc này. Trên Annotated Charts, Smart Routing giúp bảo toàn mức `94.33%` của GPT-4o.
- Trên **ChartX**, ChartAgent đạt `59.69%`, dẫn đầu toàn diện ở cả tổng thể, Unannotated Charts và Numeric QA.
- Trên tập đánh giá mới chống rò rỉ dữ liệu cùng 10 mô hình thế hệ mới, ChartAgent tiếp tục đứng đầu, vượt **GPT-5** tới `+10.48%` độ chính xác và giảm `5.72` điểm sai số tuyệt đối trung bình so với **GPT-o3**.
- Khi thay đổi ngưỡng dung sai từ `0.1%` đến `15%`, ChartAgent vẫn duy trì vị trí dẫn đầu tuyệt đối tại mọi ngưỡng.

### 5.2. Hiệu năng theo loại biểu đồ và mức độ phức tạp

- **Theo loại biểu đồ trên ChartBench Unannotated:** ChartAgent đạt bước nhảy vọt lớn nhất ở **Box Plot** với `89%` dạng ngang và `83%` dạng dọc — tăng tới `+69%`, **Stacked Bar** với `82%` ngang và `76%` dọc — tăng tới `+65%`, **Pie Ring và Sector** đạt `94%` và `80%` — tăng tới `+62%`, cùng **Combination Charts** như Bar-Line `67%` và Line-Line `65%` — tăng tới `+23%`. Trên ChartX, cải thiện mạnh nhất rơi vào Bubble, Ring và Treemap. Ngược lại, **3D Bar** đạt `6%–20%`, **Radar** đạt `20%–22%` và **Scatter đơn** đạt `6%` vẫn là các dạng thách thức nhất.
- **Theo mức độ phức tạp:** Bài báo phân tầng dữ liệu thành ba mức Easy, Medium và Hard theo hai trục Visual Complexity và Reasoning Complexity. ChartAgent dẫn đầu ở gần như toàn bộ các tầng, nổi bật là Visual Easy `+18%`, Visual Medium `+20.1%`, Reasoning Easy `+21.2%`, Reasoning Medium `+20.8%` và Reasoning Hard `+6.9%`. Phân khúc duy nhất còn hạn chế là Visual Hard ở mức `17.9%` do cấu trúc 3D, radar và mật độ chồng chéo cao.

### 5.3. Tính tổng quát Plug-and-Play trên nhiều Base MLLM

Thử nghiệm thay thế GPT-4o bằng ba Base MLLM khác trên tập Unannotated kèm Numeric QA cho thấy khung ChartAgent cải thiện đồng đều trên cả mô hình thương mại lẫn mã nguồn mở:

| Base MLLM | Mô hình đơn lẻ | Kết hợp ChartAgent | Mức cải thiện tuyệt đối |
|---|---:|---:|---:|
| GPT-4o | 31.6% | 58.3% | +26.7% |
| GPT-4o-mini | 19.8% | 43.7% | +23.9% |
| Claude 3 Haiku | 22.1% | 50.5% | +28.4% |
| Pixtral-12B | 25.8% | 38.0% | +12.2% |

### 5.4. Ablation Study, hiệu quả Visual Self-Verification và Fallback

- **Ablation Study:** So sánh ba biến thể cùng chạy vòng lặp ReAct tối đa 15 bước trên nền GPT-4o:
  - ReAct không sử dụng công cụ đạt `38.8%` tổng thể và `19.5%` trên tập Unannotated kèm Numeric QA.
  - ReAct kèm các công cụ xử lý ảnh tự nhiên tổng quát như cắt và phóng to đạt `41.4%` tổng thể và `20.5%` trên tập Unannotated kèm Numeric QA.
  - ChartAgent với bộ công cụ chuyên cho biểu đồ đạt `71.4%` tổng thể và `58.3%` trên tập Unannotated kèm Numeric QA, tương đương mức tăng `+30.0%` đến `+38.8%`. Kết quả khẳng định các thao tác ảnh tổng quát không đủ đáp ứng yêu cầu suy luận định lượng trên biểu đồ.
- **Visual Self-Verification:** Phân tích thủ công 30 quỹ đạo suy luận trên ChartBench cho thấy `50%` trường hợp công cụ chạy đúng ngay lần đầu. Ở `50%` còn lại khi công cụ gặp sự cố, ChartAgent phát hiện chính xác và kích hoạt tự phục hồi thành công `70%` số ca, chỉ còn `15%` tổng thể thất bại do lỗi tầng công cụ không thể khắc phục.
- **Cơ chế Fallback:** Tỉ lệ kích hoạt dưới `10%`, chủ yếu xuất hiện khi ước lượng chiều cao cột cho giá trị âm hoặc vô lý so với trục, OCR trả về `None` ở nhãn trục hoặc chú giải, hoặc bước tìm điểm biên trả về tập rỗng.

### 5.5. Phân tích độ trễ và chi phí vận hành

- **Độ trễ suy luận:** Một truy vấn GPT-4o Chain-of-Thought mất `6–10 giây`. Một quỹ đạo ChartAgent đầy đủ mất khoảng `90 giây` khi chạy tuần tự và giảm xuống `30 giây` khi song song hóa các bước độc lập, tương đương tốc độ của GPT-o3 ở mức `25–40 giây`.
- **Chi phí tài chính:** Chạy toàn bộ `4,952` mẫu bằng GPT-4o tốn xấp xỉ `$2,000`, bình quân `$0.40` mỗi mẫu. Chuyển sang GPT-4o-mini giúp giảm chi phí hơn 15 lần xuống còn khoảng `$0.025` mỗi mẫu, hoặc loại bỏ hoàn toàn phí API khi dùng MLLM mã nguồn mở.

---

## 6. Phân tích lỗi, Hạn chế và Hướng phát triển

### 6.1. Failure Mode Analysis

Các thất bại của ChartAgent tập trung chủ yếu ở tầng nhận diện thị giác của công cụ hơn là năng lực lập kế hoạch cấp cao của MLLM, được phân làm hai nhóm:

**Nhóm 1 — Lỗi nhận diện thị giác:**
1. **OCR bị cản trở:** Lớp phủ tối màu hoặc thành phần đồ họa dày đặc che khuất văn bản trên trục và chú giải.
2. **Độ tương phản màu kém:** Văn bản màu sáng đặt trên nền sáng chói khiến mô hình thị giác khó phát hiện.
3. **Legend Occlusion:** Hộp chú giải nằm đè trực tiếp lên thanh cột hoặc vùng dữ liệu mục tiêu.
4. **Thành phần biểu đồ chìm vào nền:** Đường trung vị trong boxplot hoặc đường lưới có màu trùng với khối biểu đồ.
5. **Lỗi phân đoạn do giao cắt với trục:** Đường trục cắt ngang đối tượng dữ liệu gây nhiễu mặt nạ phân đoạn của SAM.
6. **Chồng chéo giữa nhiều chuỗi dữ liệu:** Đường biểu diễn, điểm scatter hoặc vùng tô đè lên nhau dày đặc làm mất khả năng phân biệt ranh giới từng chuỗi.
7. **Biến dạng và phức tạp hóa hệ trục:** Hiệu ứng phối cảnh 3D hoặc đồ thị chứa nhiều trục Y có thang đo khác nhau.

**Nhóm 2 — Lỗi suy luận:**
1. **Chọn sai công cụ:** Gọi công cụ tính diện tích thay vì đo chiều cao cho bài toán tương ứng.
2. **Câu hỏi mơ hồ:** Câu hỏi không làm rõ mẫu số tham chiếu, chẳng hạn khi tính tỉ lệ trên biểu đồ tròn nhiều vòng.
3. **Trùng lặp nhãn phân cấp:** Một định danh xuất hiện đồng thời ở cả cấp cha và cấp con dẫn tới nhầm lẫn khi ghép dữ liệu.

### 6.2. Hạn chế và hướng phát triển tương lai

1. **Mở rộng phạm vi tác vụ và ngữ cảnh:** Phát triển từ QA trên biểu đồ đơn lẻ sang phân tích đa biểu đồ, hiểu toàn bộ trang slide, trích xuất dữ liệu, tóm tắt và kiểm chứng thông tin; đồng thời nghiên cứu Visual ICL kết hợp hình ảnh mẫu thay vì chỉ dùng ví dụ văn bản nhằm cân bằng giữa chất lượng hướng dẫn và độ dài ngữ cảnh.
2. **Tối ưu tốc độ và chi phí:** Áp dụng thực thi song song cho các công cụ độc lập, cơ chế Caching lưu lại mặt nạ phân đoạn, bản đồ trục và chú giải cho các truy vấn liên tiếp trên cùng biểu đồ, và xây dựng bộ phân loại định tuyến nhẹ để chỉ kích hoạt agent khi thực sự cần thiết.
3. **Tự động hóa công cụ và xử lý truy vấn mơ hồ:** Tiến tới khả năng tự sinh công cụ động theo tình huống, trang bị cơ chế nhận diện câu hỏi mơ hồ để yêu cầu người dùng làm rõ, và liên tục thay thế các mô hình OCR, phân đoạn mạnh hơn nhờ thiết kế Plug-and-Play.
4. **Đánh giá định lượng tầng công cụ:** Do thiếu nhãn chuẩn cho từng bước trung gian như mask hay mốc trục, hệ thống hiện mới đánh giá ở kết quả đầu cuối kết hợp thống kê tần suất gọi công cụ và tỉ lệ tự phục hồi.
5. **Nâng cao năng lực với biểu đồ 3D và Radar:** Nghiên cứu các module hiệu chỉnh phép chiếu 2D cho biểu đồ 3D và chuyển đổi tọa độ góc sang giá trị số cho biểu đồ Radar.
6. **An toàn triển khai:** Do tính bất định tiềm ẩn của agent tự động, tác giả khuyến nghị duy trì sự giám sát của con người khi ứng dụng trong các lĩnh vực nhạy cảm như tài chính.
