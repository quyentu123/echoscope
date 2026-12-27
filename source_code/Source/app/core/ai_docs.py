"""
ai_docs.py
==========
Nội dung trang Thông tin AI: thuật ngữ, thuật toán (cách hoạt động, phép tính) và tài liệu tham khảo, song ngữ
Việt - Anh.

Giá trị mặc định nêu trong bài lấy từ echo_params.DEFAULTS. Khi sửa thuật toán ở core/ cần cập nhật mục tương ứng.
"""

from __future__ import annotations

NHOM_THUAT_NGU = [
    {"id": "buong", "vi": "Buồng & người dùng", "en": "Chambers & users"},
    {"id": "do_thi", "vi": "Đồ thị & tô pô", "en": "Graph & topology"},
    {"id": "luong", "vi": "Luồng thông tin", "en": "Information flow"},
    {"id": "danh_gia", "vi": "So sánh & kiểm chứng", "en": "Comparison & validation"},
    {"id": "ai", "vi": "Trí tuệ nhân tạo & dữ liệu", "en": "AI & data"},
    {"id": "tin_gia", "vi": "Mạng xã hội & tin giả", "en": "Social media & fake news"},
    {"id": "nguoi_dung", "vi": "Bạn tự thêm", "en": "Added by you"},
]


def _t(nhom, vi, en, gt, gt_en):
    return {"nhom": nhom, "vi": vi, "en": en, "giai_thich": gt, "giai_thich_en": gt_en}


APP_TERMS: list[dict] = [
    _t("buong", "Buồng âm vang", "Echo chamber",
       "Một cộng đồng đạt đủ 5 điều kiện nhóm (mật độ nội bộ cao, ít liên kết ra ngoài, SCC lớn, Betti₁ cao, nội dung đồng nhất) "
       "và điều kiện 6 (đa số thành viên tự đạt cá nhân). Giao diện còn gọi là “buồng âm vang”.",
       "A community that meets all 5 group conditions (high internal density, few outside links, a large SCC, high Betti₁, "
       "homogeneous content) and condition 6 (most members qualify individually)."),
    _t("buong", "Lõi buồng", "Chamber core",
       "Người thuộc một cộng đồng là buồng VÀ tự đạt cá nhân: nằm trên một vòng thông tin không bị lấp (P5 = 1) và có ít nhất "
       "3 trong 5 chỉ số P1, P2, P3, P4, P6 vượt ngưỡng. Đây là những người giữ cho tin quay vòng trong buồng; mức nguy cơ cao.",
       "A user who belongs to a community that is a chamber AND qualifies individually: they sit on an unfilled information "
       "loop (P5 = 1) and at least 3 of the 5 indicators P1, P2, P3, P4, P6 pass their thresholds. These users keep news "
       "circulating inside the chamber; risk level high."),
    _t("buong", "Rìa buồng", "Chamber periphery",
       "Người thuộc một buồng nhưng bản thân không tự đạt cá nhân (ví dụ chỉ tương tác vào thành viên buồng mà không nằm trên vòng). "
       "Mức nguy cơ trung bình.",
       "A user who belongs to a chamber but does not qualify individually (for example they only interact with chamber "
       "members and are not on a loop). Risk level medium."),
    _t("buong", "Bong bóng cá nhân", "Personal filter bubble",
       "Người tự đạt cá nhân (tự cô lập, nằm trên vòng) dù cộng đồng của họ không phải buồng. Mức nguy cơ trung bình.",
       "A user who qualifies individually (self-isolated, on a loop) although their community is not a chamber. Risk level medium."),
    _t("buong", "Đứng cạnh buồng", "Chamber-adjacent",
       "Người không thuộc ba nhãn trên nhưng có từ 2 hàng xóm trở lên và ít nhất 50% hàng xóm là lõi buồng. Mức nguy cơ trung bình.",
       "A user with none of the three labels above who has at least 2 neighbours, at least 50% of whom are chamber cores. "
       "Risk level medium."),
    _t("buong", "Ngoài buồng", "Outside chambers",
       "Người đủ dữ liệu để đánh giá và không rơi vào nhãn nào ở trên. Mức nguy cơ thấp.",
       "A user with enough data to assess who gets none of the labels above. Risk level low."),
    _t("buong", "Thiếu dữ liệu", "Not enough data",
       "Người có dưới 2 tương tác, hoặc tính được ít hơn 3 chỉ số cá nhân. Hệ thống không kết luận gì về họ.",
       "A user with fewer than 2 interactions, or for whom fewer than 3 individual indicators can be computed. "
       "No conclusion is drawn about them."),
    _t("buong", "Tự đạt cá nhân", "Qualifies individually",
       "P5 = 1 và có ít nhất 3 chỉ số trong P1, P2, P3, P4, P6 đạt ngưỡng kép. Chỉ xét khi tính được ít nhất 3 chỉ số.",
       "P5 = 1 and at least 3 of P1, P2, P3, P4, P6 pass the double threshold. Only assessed when at least 3 indicators "
       "can be computed."),
    _t("buong", "Điểm cá nhân", "Individual score",
       "Trung bình có trọng số của các chỉ số tính được và P5 (P5 có trọng số 1,5), nằm trong [0, 1]. Dùng để sắp xếp, "
       "không dùng để kết luận nhãn.",
       "Weighted mean of the computable indicators and P5 (P5 has weight 1.5), in [0, 1]. Used for ranking, not for deciding the label."),
    _t("buong", "P1 — Tương tác nội nhóm", "P1 — In-group interaction",
       "Phần tương tác (cả vào lẫn ra, tính theo số lần) của một người nằm trong chính cộng đồng của họ.",
       "The share of a user's interactions (incoming and outgoing, counted by frequency) that stay inside their own community."),
    _t("buong", "P2 — Cô lập khỏi cộng đồng khác", "P2 — Isolation from other communities",
       "1 trừ tỉ lệ giữa số cộng đồng khác mà người này thực sự lấy tin và số cộng đồng khác họ với tới được trong 2 bước. "
       "Không với tới cộng đồng nào thì P2 = 1 và ghi “cô lập do cấu trúc mạng”.",
       "1 minus the ratio of other communities the user actually gets news from to other communities reachable within 2 hops. "
       "If none is reachable, P2 = 1 and it is marked “isolated by network structure”."),
    _t("buong", "P3 — Cô lập khỏi tin trái chiều", "P3 — Isolation from opposing news",
       "Tỉ lệ tương tác của một người thuộc phe họ tương tác nhiều nhất. Cần ít nhất 3 tương tác có phe và bộ dữ liệu có từ 2 phe.",
       "The share of a user's interactions that belong to the side they interact with most. Needs at least 3 interactions "
       "with a side and a dataset with at least 2 sides."),
    _t("buong", "P4 — Cô lập khỏi chủ đề khác", "P4 — Isolation from other topics",
       "1 trừ entropi chuẩn hoá của phân bố chủ đề trong các tương tác của người đó. Chỉ một chủ đề thì P4 = 1; trải đều mọi chủ đề thì P4 = 0.",
       "1 minus the normalised entropy of the topic distribution of the user's interactions. One topic only gives P4 = 1; "
       "evenly spread across all topics gives P4 = 0."),
    _t("buong", "P5 — Vòng thông tin qua người này", "P5 — Information loop through the user",
       "Bằng 1 khi người này nằm trên ít nhất một vòng khép kín có hướng dài 3–6 người trong cộng đồng và vòng đó không bị lấp. "
       "Đây là chỉ số duy nhất dùng đồng điều đường ở cấp cá nhân và là điều kiện bắt buộc để tự đạt.",
       "Equals 1 when the user sits on at least one directed closed loop of 3–6 users inside the community that is not filled. "
       "It is the only individual indicator that uses path homology and is mandatory for qualifying."),
    _t("buong", "P6 — Độ phủ vòng", "P6 — Loop coverage",
       "Phần tương tác ra của một người đi tới những người cùng thành phần liên thông mạnh (≥ 3 người) và cùng cộng đồng.",
       "The share of a user's outgoing interactions that go to users in the same strongly connected component (≥ 3 users) "
       "and the same community."),
    _t("buong", "Ngưỡng kép", "Double threshold",
       "Một chỉ số chỉ “đạt” khi vừa ≥ phân vị của bộ dữ liệu (mặc định phân vị 70) vừa ≥ một sàn tuyệt đối. Phân vị chống ngưỡng tuỳ tiện; "
       "sàn chống việc bộ dữ liệu nào cũng có 30% người “đạt”.",
       "An indicator only passes when it is both ≥ the dataset percentile (70th by default) and ≥ an absolute floor. "
       "The percentile avoids arbitrary cut-offs; the floor avoids 30% of users passing in every dataset."),
    _t("buong", "Ngưỡng phân vị", "Percentile threshold",
       "Ngưỡng lấy từ chính phân bố của dữ liệu đang xét: phân vị 70 nghĩa là “cao hơn 70% cộng đồng (hoặc người dùng) còn lại”. "
       "Vì vậy kết quả là tương đối theo từng bộ dữ liệu.",
       "A threshold taken from the distribution of the data itself: the 70th percentile means “higher than 70% of the other "
       "communities (or users)”. Results are therefore relative to each dataset."),
    _t("buong", "Cộng đồng", "Community",
       "Nhóm người tương tác với nhau nhiều hơn với bên ngoài, do thuật toán Louvain chia. Buồng luôn là một cộng đồng, "
       "nhưng phần lớn cộng đồng không phải buồng.",
       "A group of users who interact with each other more than with the outside, found by the Louvain algorithm. "
       "A chamber is always a community, but most communities are not chambers."),
    _t("buong", "Cộng đồng có dấu hiệu buồng", "Community with chamber signals",
       "Cộng đồng chưa phải buồng nhưng chỉ thiếu tối đa 1 điều kiện, có Betti₁ ≥ 1 và ít nhất 3 người nằm trên vòng. "
       "Được đánh dấu để theo dõi, không tính là buồng.",
       "A community that is not a chamber but misses at most 1 condition, has Betti₁ ≥ 1 and at least 3 users on a loop. "
       "It is flagged for follow-up and does not count as a chamber."),
    _t("buong", "5 điều kiện nhóm", "The 5 group conditions",
       "Mật độ nội bộ > α; liên kết ra ngoài < β; tỉ lệ SCC lớn nhất > γ_scc; Betti₁ > γ; tỷ lệ tin giả > δ "
       "(hoặc quan điểm đồng nhất ≥ δ khi dữ liệu có nhãn lập trường). Mọi ngưỡng lấy theo phân vị.",
       "Internal density > α; outside links < β; largest-SCC ratio > γ_scc; Betti₁ > γ; fake ratio > δ "
       "(or stance homogeneity ≥ δ when the data has stance labels). All thresholds are percentiles."),
    _t("buong", "Điều kiện 6", "Condition 6",
       "Trong số thành viên đủ dữ liệu, ít nhất 50% tự đạt cá nhân và có ít nhất 3 người tự đạt. Điều kiện này buộc buồng phải "
       "được xác nhận từ hành vi của từng người, không chỉ từ hình dạng của nhóm.",
       "Among members with enough data, at least 50% qualify individually and at least 3 users qualify. It forces a chamber "
       "to be confirmed by individual behaviour, not only by the shape of the group."),
    _t("buong", "Mật độ nội bộ", "Internal density",
       "Số cạnh có hướng giữa các thành viên chia cho số cạnh tối đa có thể có, n·(n − 1).",
       "Number of directed edges among members divided by the maximum possible, n·(n − 1)."),
    _t("buong", "Liên kết ra ngoài", "Outside links",
       "Số cạnh nối một thành viên với người ngoài chia cho tổng số cạnh chạm tới cộng đồng. Càng thấp càng khép kín.",
       "Edges connecting a member with an outsider divided by all edges touching the community. Lower means more closed."),
    _t("buong", "Tỷ lệ tin giả", "Fake ratio",
       "Trung bình, trên các thành viên, của tỉ lệ tương tác mang nhãn “giả” mà mỗi người tham gia.",
       "The mean, over members, of the share of each user's interactions labelled “fake”."),
    _t("buong", "Quan điểm đồng nhất", "Stance homogeneity",
       "Tỉ lệ thành viên (có nhãn lập trường) thuộc lập trường chiếm đa số của cộng đồng. Thay cho tỷ lệ tin giả khi bộ dữ liệu có cột lập trường.",
       "The share of members (with a stance label) who hold the community's majority stance. It replaces the fake ratio "
       "when the dataset has stance columns."),
    _t("buong", "Loại buồng", "Chamber type",
       "Buồng tin giả, buồng tin thật hoặc buồng quan điểm — theo phe chiếm đa số trong các tương tác nội bộ của buồng.",
       "Fake-news chamber, real-news chamber or opinion chamber — by the majority side of the chamber's internal interactions."),
    _t("buong", "Phe", "Side",
       "Phía của một tương tác: nhãn thật/giả của tin, hoặc lập trường của tác giả khi bộ dữ liệu có cột lập trường.",
       "The side of an interaction: the real/fake label of the news, or the author's stance when the dataset has stance columns."),
    _t("buong", "Tin trái chiều", "Opposing news",
       "Tương tác với nội dung thuộc phe khác với phe chủ đạo của người đó (hoặc của buồng).",
       "An interaction with content from a side other than the user's (or the chamber's) dominant side."),
    _t("buong", "Cô lập khỏi cộng đồng khác / tin trái chiều / chủ đề khác", "Isolation from other communities / opposing news / other topics",
       "Ba số đo mức khép kín của một buồng trong hồ sơ buồng: ít liên kết ra ngoài; ít tin trái chiều hơn mức chung của bộ dữ liệu; "
       "chỉ phủ một phần nhỏ các chủ đề của bộ dữ liệu.",
       "Three measures of how closed a chamber is, shown in its profile: few outside links; less opposing news than the dataset "
       "as a whole; coverage of only a small part of the dataset's topics."),
    _t("buong", "Mã người dùng", "User code",
       "Mã ẩn danh dạng U0001, U0002… gán theo thứ tự xuất hiện đầu tiên trong dữ liệu. Cùng một mã ở mọi trang trỏ về cùng một người.",
       "An anonymised code such as U0001, U0002… assigned in order of first appearance in the data. The same code on every "
       "page refers to the same user."),
    _t("do_thi", "Cạnh / tương tác", "Edge / interaction",
       "Cạnh u → v nghĩa là u tương tác (đăng lại, trả lời, nhắc tới) với nội dung của v. Nhiều lần tương tác gộp thành một cạnh có trọng số.",
       "An edge u → v means u interacted (reposted, replied, mentioned) with v's content. Repeated interactions are merged "
       "into one weighted edge."),
    _t("do_thi", "Chiều thông tin", "Direction of information",
       "Thông tin chảy ngược chiều cạnh: u → v thì tin đi từ v sang u. Mũi tên trên sơ đồ luồng vẽ theo chiều thông tin.",
       "Information flows against the edge: for u → v, news goes from v to u. Arrows in the flow views follow the direction of information."),
    _t("do_thi", "Nguồn / khán giả", "Sources / audience",
       "Nguồn của một người = những người họ tương tác với nội dung (hàng xóm ra). Khán giả = những người tương tác với nội dung của họ (hàng xóm vào).",
       "A user's sources = the users whose content they interact with (out-neighbours). Their audience = the users who "
       "interact with their content (in-neighbours)."),
    _t("do_thi", "Sự kiện", "Event",
       "Một tin/bài gốc cùng mọi tương tác quanh nó (cùng event_id). Phe và chủ đề được gán theo sự kiện.",
       "One original post together with all interactions around it (same event_id). Sides and topics are assigned per event."),
    _t("do_thi", "SCC — thành phần liên thông mạnh", "SCC — strongly connected component",
       "Nhóm người mà từ ai cũng đi được tới mọi người khác theo chiều cạnh. “SCC lớn nhất” là tỉ lệ thành viên nằm trong SCC lớn nhất của cộng đồng.",
       "A group in which every user can reach every other user along edge directions. “Largest SCC” is the share of members "
       "inside the community's largest SCC."),
    _t("do_thi", "Betti₀", "Betti₀",
       "Số thành phần liên thông yếu của đồ thị (số “mảnh” rời nhau).",
       "The number of weakly connected components of the graph (separate pieces)."),
    _t("do_thi", "Betti₁", "Betti₁",
       "Số vòng thông tin có hướng độc lập mà không bị lấp. Cộng đồng có Betti₁ cao là nơi tin quay vòng theo nhiều đường khác nhau.",
       "The number of independent directed information loops that are not filled. A community with high Betti₁ is one where "
       "news circulates along many different routes."),
    _t("do_thi", "Vòng thông tin (chu trình)", "Information loop (cycle)",
       "Chuỗi người khép kín a → b → c → … → a từ 3 người trở lên: tin của một người quay lại với chính họ qua những người khác.",
       "A closed chain a → b → c → … → a of 3 or more users: a user's news comes back to them through other users."),
    _t("do_thi", "Vòng không bị lấp", "Unfilled loop",
       "Vòng không viết được thành tổng biên của các tam giác, hình vuông (và cặp hai chiều) trong đồ thị. Vòng bị lấp chỉ là hệ quả "
       "của các đường tắt sẵn có nên không được tính vào Betti₁.",
       "A loop that cannot be written as a sum of boundaries of triangles, squares (and two-way pairs) in the graph. "
       "A filled loop is just a consequence of existing shortcuts, so it does not count towards Betti₁."),
    _t("do_thi", "Tam giác / hình vuông (2-đường)", "Triangle / square (2-paths)",
       "Tam giác: a → b → c kèm cạnh tắt a → c. Hình vuông: hai đường a → b → c và a → b′ → c cùng đầu cùng cuối. "
       "Đây là các “miếng vá” có thể lấp một vòng.",
       "Triangle: a → b → c with the shortcut a → c. Square: two routes a → b → c and a → b′ → c with the same ends. "
       "These are the “patches” that can fill a loop."),
    _t("do_thi", "Biến thể chính quy / không chính quy", "Regular / non-regular variant",
       "Hai cách tính đồng điều đường. Chính quy (mặc định): cặp hai chiều a ⇄ b bị lấp, không tính là vòng. "
       "Không chính quy: mỗi cặp hai chiều được đếm là một vòng.",
       "Two ways of computing path homology. Regular (default): a two-way pair a ⇄ b is filled and is not a loop. "
       "Non-regular: each two-way pair counts as a loop."),
    _t("do_thi", "Độ mô-đun", "Modularity",
       "Thước đo chất lượng của một cách chia cộng đồng: phần cạnh nằm trong cộng đồng trừ đi phần kỳ vọng nếu nối ngẫu nhiên với cùng bậc đỉnh.",
       "A quality measure of a community split: the share of edges inside communities minus what is expected if edges were "
       "placed at random with the same degrees."),
    _t("do_thi", "Bậc vào / bậc ra", "In-degree / out-degree",
       "Bậc vào: số người tương tác với nội dung của mình. Bậc ra: số người mà mình tương tác với nội dung của họ.",
       "In-degree: number of users who interact with your content. Out-degree: number of users whose content you interact with."),
    _t("luong", "Cổng vào", "Gateway",
       "Thành viên buồng có tương tác với nội dung của người ngoài buồng — điểm mà thông tin bên ngoài lọt vào.",
       "A chamber member who interacts with content from outside the chamber — the point where outside information gets in."),
    _t("luong", "Khởi phát", "Originator",
       "Tác giả gốc của một sự kiện: nội dung của họ được người khác tương tác, còn họ không tương tác với ai trong sự kiện đó.",
       "The original author of an event: others interact with their content while they interact with nobody in that event."),
    _t("luong", "Khuếch đại", "Amplifier",
       "Thành viên có nhiều khán giả trong buồng nhất — nội dung của họ được nhiều thành viên khác phát tán tiếp.",
       "The members with the largest audience inside the chamber — their content is passed on by many other members."),
    _t("luong", "Vòng tiêu biểu", "Representative loop",
       "Vài vòng khép kín của buồng được chọn để hiển thị, ưu tiên vòng lặp lại nhiều lần và ngắn, viết theo chiều thông tin.",
       "A few closed loops of the chamber picked for display, preferring loops repeated many times and short ones, "
       "written in the direction of information."),
    _t("luong", "Nguồn tin ban đầu / Chỉ phát tán / Phát tán & nhận / Chỉ nhận", "Original source / Spreads only / Spreads & receives / Receives only",
       "Vai trò của từng người trong luồng của một cộng đồng: là tác giả gốc và không nhận từ ai; chỉ có người nhận tin từ mình; "
       "vừa phát vừa nhận; hoặc chỉ nhận.",
       "A user's role in a community's flow: an original author who receives from nobody; someone others receive from; "
       "someone who both spreads and receives; or someone who only receives."),
    _t("luong", "Cầu nối", "Bridge",
       "Người lấy tin từ ít nhất 3 cộng đồng khác ngoài cộng đồng của mình.",
       "A user who gets news from at least 3 communities other than their own."),
    _t("luong", "Độ cởi mở", "Openness",
       "Tỉ lệ tương tác trái phe của một người, có làm trơn: (số tương tác trái phe + 1) / (số tương tác có phe + 2).",
       "A user's smoothed share of opposing-side interactions: (opposing interactions + 1) / (interactions with a side + 2)."),
    _t("luong", "Mốc cô lập", "Isolation point",
       "Thời điểm đầu tiên mà trong 3 cửa sổ liên tiếp (mỗi cửa sổ 5 tương tác) cả tỉ lệ tương tác nội bộ lẫn tỉ lệ cùng phe đều ≥ 0,7. "
       "Chỉ tính khi dữ liệu có thời gian thật.",
       "The first moment when, for 3 consecutive windows (5 interactions each), both the in-community share and the same-side "
       "share are ≥ 0.7. Only computed when the data has real timestamps."),
    _t("ai", "Dòng gốc / mượn / vá / tổng hợp", "Original / borrowed / patched / synthetic rows",
       "Nguồn gốc từng dòng của bộ dữ liệu mô phỏng: lấy nguyên từ nguồn đã chọn; mượn thêm dữ liệu thật phù hợp; dòng thêm vào để khép vòng "
       "hoặc tăng gắn kết; dòng sinh hoàn toàn bằng máy.",
       "The origin of each row of a simulated dataset: taken as is from the selected sources; real data borrowed in addition; "
       "rows added to close loops or tighten the group; rows generated entirely by machine."),
    _t("ai", "Cạnh vá", "Patched edge",
       "Cạnh do bước vá thêm vào bộ dữ liệu mô phỏng. Vẽ bằng nét đứt trên sơ đồ khi bật “Hiện cạnh vá”.",
       "An edge added to a simulated dataset by patching. Drawn dashed on the graph when “Show patched edges” is on."),
    _t("ai", "Buồng tự nhiên / nhờ vá / tổng hợp", "Natural / patched / synthetic chamber",
       "Buồng của bộ dữ liệu mô phỏng vẫn là buồng khi bỏ hết dòng vá (tự nhiên); chỉ thành buồng nhờ dòng vá; hoặc gồm toàn người dùng sinh bằng máy.",
       "A chamber of a simulated dataset that is still a chamber without the patched rows (natural); one that only exists "
       "thanks to patched rows; or one made entirely of generated users."),
    _t("ai", "Phản chứng bỏ vá", "Unpatched counter-check",
       "Chạy lại phép kiểm tra buồng chỉ với dòng gốc và dòng mượn, giữ nguyên cách chia cộng đồng và ngưỡng, để biết buồng có tồn tại nếu không vá.",
       "Re-running the chamber test with original and borrowed rows only, keeping the same communities and thresholds, "
       "to see whether the chamber would exist without patching."),
    _t("ai", "Buồng thiết kế", "Designed chamber",
       "Trong mô phỏng mạng xã hội: cộng đồng được tạo sẵn với quan điểm cực đoan, theo dõi khép kín và hoạt động nhiều. "
       "Không chắc vẫn là buồng ở cuối mô phỏng; đáp án buồng được đo lại trên mạng cuối cùng.",
       "In the social network simulation: a community created with extreme stances, closed following and high activity. "
       "It is not guaranteed to still be a chamber at the end; the ground truth is measured again on the final network."),
    _t("ai", "Cộng đồng dễ phân cực", "Polarisable community",
       "Cộng đồng thường trong mô phỏng mạng xã hội có thể tự thành buồng qua tương tác (bỏ theo dõi người bất đồng, quan điểm dịch theo số đông). "
       "Đây là cách mô phỏng sinh ra buồng tự phát, không do thiết kế.",
       "An ordinary community in the social network simulation that may turn into a chamber through interaction (unfollowing people who disagree, "
       "stances drifting towards the majority). This is how the simulation produces chambers that were not designed."),
    _t("ai", "Đáp án buồng (mô phỏng)", "Ground-truth chamber (simulation)",
       "Danh sách buồng mà mô phỏng biết chắc, đo trên mạng cuối cùng: tỉ lệ theo dõi nội bộ ≥ 0,75, độ lệch quan điểm ≤ 0,25 và |quan điểm trung bình| ≥ 0,45. "
       "Dùng để so với kết quả phát hiện buồng của hệ thống.",
       "The chambers the simulation knows for sure, measured on the final network: internal follow share ≥ 0.75, stance spread ≤ 0.25 and |mean stance| ≥ 0.45. "
       "Used to check the system's chamber detection."),
    _t("ai", "Số buồng ngẫu nhiên", "Random chamber count",
       "Lựa chọn ở ô số buồng của trang Mô phỏng dữ liệu. Với bộ dữ liệu đã nạp: không đặt mục tiêu và không vá. Với mô phỏng mạng xã hội: "
       "số buồng thiết kế được bốc theo hạt giống (0, 1 hoặc nhiều), nên kết quả không biết trước.",
       "An option in the chamber-count field of the Data simulation page. For loaded datasets: no target and no patching. For the social network simulation: "
       "the number of designed chambers is drawn from the seed (0, 1 or several), so the outcome is not known in advance."),
    _t("ai", "Lăn cầu tuyết (lấy mẫu lan dần)", "Snowball sampling",
       "Bắt đầu từ vài người hoạt động nhiều nhất rồi lan sang hàng xóm cho đủ số người cần lấy. Giữ được các cụm và vòng, "
       "khác với cắt dòng ngẫu nhiên.",
       "Start from a few of the most active users and spread to neighbours until enough users are collected. It preserves "
       "clusters and loops, unlike dropping rows at random."),
    _t("ai", "Tập giữ lại", "Held-out set",
       "Phần dữ liệu có nhãn không dùng để huấn luyện, chỉ dùng để chấm điểm mô hình. Ở đây chia theo bộ dữ liệu để không chấm trên chính bộ dữ liệu vừa học.",
       "Labelled data not used for training, only for scoring the model. Here it is split by dataset so a model is not "
       "scored on the dataset it just learned from."),
    _t("ai", "F1 trung bình các lớp", "Macro-F1",
       "Trung bình cộng điểm F1 của từng lớp, mỗi lớp nặng như nhau dù ít hay nhiều mẫu.",
       "The plain average of the per-class F1 scores, each class weighing the same regardless of its size."),
    _t("ai", "Không cần mẫu (zero-shot, NLI)", "Zero-shot (NLI)",
       "Phân loại không cần dữ liệu huấn luyện riêng: hỏi mô hình suy diễn ngôn ngữ “văn bản này có ủng hộ câu ‘Đây là một bài viết về X’ không?” "
       "cho từng chủ đề X rồi chọn chủ đề có xác suất cao nhất.",
       "Classification without task-specific training data: a language-inference model is asked “does this text support "
       "‘This is a post about X’?” for each topic X, and the most probable topic wins."),
    _t("ai", "Mô hình học dần", "Incrementally learning model",
       "Mô hình được huấn luyện lại từ đầu mỗi khi kho nhãn thật có thêm đủ mẫu mới. Bản mới chỉ thay bản cũ khi không tệ hơn trên cùng tập giữ lại.",
       "A model retrained from scratch whenever enough new true labels accumulate. A new version only replaces the old one "
       "when it is not worse on the same held-out set."),
    _t("danh_gia", "Độ nghiêng xᵢ", "Leaning xᵢ",
       "Trung bình của +1 / −1 trên các tương tác một người tham gia (+1 = tin giả hoặc lập trường thứ nhất, −1 = phía còn lại). "
       "Dùng trong các phương pháp CON, MPR, CIN, RWC, INF.",
       "The mean of +1 / −1 over the interactions a user takes part in (+1 = fake news or the first stance, −1 = the other side). "
       "Used by the CON, MPR, CIN, RWC and INF methods."),
    _t("danh_gia", "Độ thuần", "Purity",
       "Tỉ lệ thành viên có nhãn thuộc nhãn chiếm đa số của cộng đồng.",
       "The share of labelled members who carry the community's majority label."),
    _t("danh_gia", "Độ dẫn", "Conductance",
       "Trọng số cạnh cắt ra ngoài chia cho thể tích nhỏ hơn giữa cộng đồng và phần còn lại. Càng thấp càng tách biệt.",
       "Weight of edges leaving the community divided by the smaller volume of the community and the rest. Lower means more separated."),
    _t("danh_gia", "RWC (Random Walk Controversy)", "RWC (Random Walk Controversy)",
       "Đo mức tách biệt của hai phía bằng bước ngẫu nhiên: xác suất một bước xuất phát ở phía nào thì dừng ở chính phía đó, "
       "trừ xác suất dừng ở phía kia. Gần 1 là tách biệt mạnh.",
       "Measures how separated two sides are with random walks: the probability that a walk starting on a side ends on the "
       "same side, minus the probability of ending on the other. Close to 1 means strong separation."),
    _t("danh_gia", "Jaccard", "Jaccard",
       "Độ trùng nhau của hai tập: số phần tử chung chia cho số phần tử của hợp hai tập.",
       "Overlap of two sets: the number of shared elements divided by the size of their union."),
    _t("danh_gia", "Precision / Recall / F1", "Precision / Recall / F1",
       "Độ chính xác P: trong số người bị gọi là lõi buồng, bao nhiêu phần đúng. Độ phủ R: trong số lõi thật, bao nhiêu phần tìm được. "
       "F1 = 2·P·R / (P + R).",
       "Precision: of the users called chamber cores, the share that is correct. Recall: of the true cores, the share found. "
       "F1 = 2·P·R / (P + R)."),
    _t("danh_gia", "Kịch bản có đáp án (S1–S8)", "Scenarios with known answers (S1–S8)",
       "Dữ liệu tổng hợp trong đó biết trước ai là lõi buồng. S2, S3, S5, S6 là “bẫy”: trông giống buồng nhưng đáp án là không có buồng.",
       "Synthetic data in which the chamber cores are known in advance. S2, S3, S5 and S6 are “traps”: they look like "
       "chambers but the correct answer is no chamber."),
    _t("danh_gia", "Mô hình ngẫu nhiên đối chứng", "Null model",
       "Đồ thị ngẫu nhiên giữ nguyên bậc vào/ra của mọi người (và có thể cả số cạnh trong/ngoài từng cộng đồng). "
       "So kết quả thật với nó để biết cấu trúc tìm được có phải do ngẫu nhiên.",
       "A random graph that keeps everyone's in/out-degree (and optionally the within/between-community edge counts). "
       "Real results are compared with it to check the structure found is not due to chance."),
    _t("danh_gia", "ARI (Adjusted Rand Index)", "ARI (Adjusted Rand Index)",
       "Độ giống nhau của hai cách chia cộng đồng, đã hiệu chỉnh cho trùng hợp ngẫu nhiên: 1 = giống hệt, khoảng 0 = như ngẫu nhiên.",
       "Similarity of two community splits, corrected for chance: 1 = identical, about 0 = as good as random."),
    _t("tin_gia", "Buồng âm vang (theo tài liệu)", "Echo chamber (in the literature)",
       "Môi trường trong đó quan điểm của một người về một chủ đề được củng cố do lặp đi lặp lại tương tác với những người cùng quan điểm. "
       "Cần đồng thời hai yếu tố: (1) phân cực quan điểm về một chủ đề gây tranh cãi và (2) tương tác đồng chất — ưu tiên tương tác với người giống mình "
       "(Cinelli et al. 2020). Ross Arguedas et al. (2022) mô tả là một không gian truyền thông khép kín, vừa khuếch đại thông điệp bên trong "
       "vừa cách ly chúng khỏi phản bác.",
       "An environment in which a person's opinion on a topic is reinforced by repeated interactions with like-minded peers. "
       "Two ingredients must co-exist: (1) opinion polarisation on a controversial topic and (2) homophilic interactions — a preference "
       "for interacting with similar people (Cinelli et al. 2020). Ross Arguedas et al. (2022) describe it as a bounded, enclosed media "
       "space that both magnifies the messages inside it and insulates them from rebuttal."),
    _t("tin_gia", "Buồng âm vang khác bong bóng lọc", "Echo chamber vs filter bubble",
       "Bong bóng lọc là một dạng buồng âm vang sinh ra chủ yếu do thuật toán xếp hạng cá nhân hoá, người dùng không chủ động chọn. "
       "Buồng âm vang thì không nói vì sao người ta ở trong đó — có thể do tự chọn. Tổng quan của Ross Arguedas et al. (2022) không tìm thấy "
       "bằng chứng ủng hộ giả thuyết bong bóng lọc: thuật toán của công cụ tìm kiếm và mạng xã hội thường làm nguồn tin đa dạng hơn một chút; "
       "buồng chủ yếu hình thành do một nhóm nhỏ người rất thiên vị tự chọn.",
       "A filter bubble is an echo chamber produced mainly by personalised ranking algorithms, without the user's active choice. "
       "“Echo chamber” does not say why people are in it — they may have chosen it. The review by Ross Arguedas et al. (2022) finds no "
       "support for the filter-bubble hypothesis: algorithmic selection in search and social media generally leads to slightly more "
       "diverse news use; chambers form mainly through self-selection by a small minority of highly partisan people."),
    _t("tin_gia", "Phân cực quan điểm", "Opinion polarisation",
       "Trạng thái mà phân bố độ nghiêng P(x) của người dùng trên thang [−1, +1] có hai đỉnh tách xa, người trung lập vắng mặt hoặc rất ít "
       "(Cinelli et al. 2020). Quattrociocchi et al. (2016) coi một người là phân cực khi ít nhất 95% lượt thích của họ thuộc về một phía; "
       "trên Facebook Ý, 76,79% người tương tác với trang khoa học và 91,53% người tương tác với trang thuyết âm mưu là phân cực.",
       "A state in which the distribution of user leanings P(x) on [−1, +1] has two well-separated peaks, with neutral users absent or "
       "rare (Cinelli et al. 2020). Quattrociocchi et al. (2016) call a user polarised when at least 95% of their likes fall on one side; "
       "on Italian Facebook, 76.79% of users on science pages and 91.53% of users on conspiracy pages were polarised."),
    _t("tin_gia", "Ba kiểu phân cực", "Three kinds of polarisation",
       "Phân cực ý thức hệ: mức người dân bất đồng về các vấn đề chính trị. Phân cực cảm xúc: cảm nhận (thường tiêu cực) về “phía bên kia”. "
       "Phân cực khán giả tin tức: khán giả của các kênh tin trong một nước nghiêng hẳn về một phe hay pha trộn (Ross Arguedas et al. 2022). "
       "Buồng trong hệ thống này gần nhất với phân cực trong tương tác, không đo trực tiếp ba kiểu trên.",
       "Ideological polarisation: how much people disagree on political issues. Affective polarisation: people's (often negative) feelings "
       "about “the other side”. News audience polarisation: whether audiences of a country's news outlets are partisan or mixed "
       "(Ross Arguedas et al. 2022). Chambers in this system are closest to polarisation in interactions and do not measure these three directly."),
    _t("tin_gia", "Tương tác đồng chất (homophily)", "Homophilic interaction",
       "Xu hướng tương tác với người có quan điểm giống mình. Cinelli et al. (2020) đo bằng mối tương quan giữa độ nghiêng của một người xᵢ "
       "và độ nghiêng trung bình của hàng xóm xᵢᴺ: trên Facebook (vắc-xin) và Twitter (phá thai) có hai cụm tách biệt rõ, còn Reddit và Gab chỉ có một cụm.",
       "The tendency to interact with like-minded people. Cinelli et al. (2020) measure it by the correlation between a user's leaning xᵢ "
       "and the mean leaning of their neighbours xᵢᴺ: Facebook (vaccines) and Twitter (abortion) show two clearly separated clusters, "
       "while Reddit and Gab show only one."),
    _t("tin_gia", "Tập ảnh hưởng (mô phỏng SIR)", "Set of influence (SIR simulation)",
       "Những người nhận được tin khi mô phỏng lan truyền kiểu dịch bệnh SIR bắt đầu từ một người i. Độ nghiêng trung bình μᵢ của tập này "
       "cho biết tin của i đến với ai: nếu μ tăng theo độ nghiêng x của người phát thì tin chủ yếu đến người cùng phía — dấu hiệu có buồng "
       "(Cinelli et al. 2020).",
       "The users reached when an SIR epidemic-style spread is simulated starting from user i. The mean leaning μᵢ of this set shows who "
       "i's news reaches: if μ grows with the seed's leaning x, news mostly reaches the same side — a sign of chambers (Cinelli et al. 2020)."),
    _t("tin_gia", "Đồng nhất cạnh (edge homogeneity)", "Edge homogeneity",
       "Mức giống nhau về phân cực của hai người ở hai đầu một lượt chia sẻ, thường tính bằng tích ρᵢ·ρⱼ. Quattrociocchi et al. (2016) thấy "
       "đồng nhất cạnh trung bình của các thác chia sẻ trên Facebook luôn dương và dồn về gần 1: tin chỉ chạy giữa những người cùng phía, "
       "kích thước thác xấp xỉ kích thước buồng.",
       "How similar the polarisation of the two users at the ends of a share is, usually the product ρᵢ·ρⱼ. Quattrociocchi et al. (2016) "
       "found the mean edge homogeneity of Facebook sharing cascades is always positive and concentrated near 1: news only flows between "
       "users on the same side, and cascade size approximates the chamber size."),
    _t("tin_gia", "Tiếp xúc chọn lọc (selective exposure)", "Selective exposure",
       "Xu hướng chủ động tìm thông tin hợp với niềm tin sẵn có và tránh thông tin trái chiều; gắn với thiên kiến xác nhận và lý thuyết bất hoà nhận thức. "
       "Quattrociocchi et al. (2016): người theo trang thuyết âm mưu chiếm khoảng 80% lượt thích/bình luận vào các bài châm biếm cố tình sai, "
       "còn bài đính chính bị bỏ qua (dưới 1,3% số người này từng tương tác) và người có tương tác lại hoạt động mạnh hơn trong buồng.",
       "The tendency to seek information that agrees with existing beliefs and avoid contrary information; linked to confirmation bias and "
       "cognitive dissonance theory. Quattrociocchi et al. (2016): conspiracy-page users made about 80% of likes/comments on deliberately "
       "false satirical posts, while debunking posts were ignored (fewer than 1.3% of these users ever interacted) and those who did became "
       "more active inside the chamber."),
    _t("danh_gia", "Ablation", "Ablation",
       "Thí nghiệm bỏ bớt từng thành phần (ví dụ bỏ P5) để đo thành phần đó đóng góp bao nhiêu vào độ chính xác.",
       "An experiment that removes one component at a time (for example P5) to measure how much it contributes to accuracy."),
]


GLOSSARY_EN: dict = {
    "echo chamber": ("tin_gia", "An information environment where users mostly meet views like their own and rarely see opposing ones."),
    "filter bubble": ("tin_gia", "Personalisation algorithms recommend only what suits a user's taste, gradually narrowing what they see."),
    "confirmation bias": ("tin_gia", "The tendency to believe or look for information that supports existing beliefs and ignore contrary evidence."),
    "congeniality bias": ("tin_gia", "The tendency to prefer information that fits one's existing views or tastes."),
    "cross-cutting exposure": ("tin_gia", "How much a person is exposed to information or views that differ from their own stance."),
    "fake news": ("tin_gia", "False information presented in the form of news."),
    "misinformation": ("tin_gia", "Inaccurate information, not necessarily meant to deceive."),
    "disinformation": ("tin_gia", "False information created or spread ON PURPOSE to deceive — unlike misinformation, which need not be intentional."),
    "fact-check": ("tin_gia", "Verifying whether a claim is true or false, usually done by dedicated organisations (e.g. Politifact, Snopes)."),
    "rumor": ("tin_gia", "Information that is spreading without having been verified as true or false at the time."),
    "viral": ("tin_gia", "Content that is shared and spreads very quickly on social media."),
    "retweet": ("tin_gia", "Reposting someone else's post verbatim to one's own profile."),
    "propagation tree": ("tin_gia", "A tree recording the chain of retweets/replies of one post, common in datasets such as Twitter15/16 and PHEME."),
    "social network": ("tin_gia", "A platform that lets users connect and share content with each other (Twitter/X, Facebook…)."),
    "community detection": ("do_thi", "Splitting a graph into groups (communities) with denser links inside than towards the outside."),
    "louvain": ("do_thi", "A fast community-detection algorithm based on modularity optimisation, often used as a baseline."),
    "girvan-newman": ("do_thi", "A community-detection algorithm that repeatedly removes the edges with the highest betweenness."),
    "betti number": ("do_thi", "A topological quantity counting the “holes” of a structure in each dimension (Betti₀ = connected components, Betti₁ = independent cycles)."),
    "path homology": ("do_thi", "A branch of algebraic topology that studies the “holes” of DIRECTED graphs through their paths."),
    "topology": ("do_thi", "The branch of mathematics that studies properties of space preserved under continuous deformation."),
    "directed graph": ("do_thi", "A graph in which every edge has a direction (A follows B is different from B follows A)."),
    "in-degree": ("do_thi", "The number of DIRECTED edges going INTO a node (e.g. how many users interact with an account)."),
    "out-degree": ("do_thi", "The number of DIRECTED edges going OUT of a node (e.g. how many accounts a user interacts with)."),
    "overfitting": ("ai", "A model memorises the noise of the training set, so it does worse on new data despite very high training accuracy."),
    "underfitting": ("ai", "A model that is too simple or under-trained and performs poorly even on the training set."),
    "neural network": ("ai", "A machine-learning model inspired by biological neurons, made of several layers of weighted connections."),
    "transformer": ("ai", "A neural-network architecture based on attention, the basis of most modern NLP models (BERT, GPT…)."),
    "bert": ("ai", "A pretrained Transformer language model, usually fine-tuned for specific tasks."),
    "roberta": ("ai", "An improved version of BERT pretrained on a large corpus — the app uses a version fine-tuned for English fake-news classification."),
    "phobert": ("ai", "A BERT model trained for Vietnamese — the app uses a version fine-tuned for Vietnamese fake-news classification."),
    "pretrained": ("ai", "A model already trained (usually by someone else) on large data, ready to download and use."),
    "fine-tuning": ("ai", "Further training of an existing model on a smaller, more specialised dataset for one task."),
    "inference": ("ai", "Using a trained model to make predictions on new data — the model's weights are NOT updated."),
    "tf-idf": ("ai", "A way of weighting a word in a text by how often it appears, down-weighting words that are common everywhere."),
    "k-means": ("ai", "A clustering algorithm that splits data into K groups by distance to cluster centres."),
    "logistic regression": ("ai", "A simple machine-learning model for binary classification, based on the sigmoid function."),
    "ground truth": ("ai", "A label or answer confirmed to be correct in reality, used as the standard for evaluating a model."),
    "proxy label": ("ai", "A label DERIVED from another rule or measure, used in place of a true label when none is available."),
    "dataset": ("ai", "A structured collection of data used for analysis or model training."),
    "corpus": ("ai", "A large collection of text used to train or evaluate language models."),
    "benchmark": ("danh_gia", "A shared dataset or yardstick for comparing the performance of different methods."),
    "baseline": ("danh_gia", "A simple, common method used as the reference point for a newly proposed method."),
    "accuracy": ("danh_gia", "The share of correct predictions among all samples."),
    "crawl": ("ai", "Automatically downloading or collecting data from the web (e.g. article content from a URL)."),
    "api": ("ai", "A mechanism that lets two programs talk to each other following a predefined convention."),
    "offline inference": ("ai", "Running a model's predictions on the local machine, without calling an external server over the Internet."),
}


def _r(text, url=None):
    return {"text": text, "url": url}


REFERENCES: dict = {
    "glmy2012": _r("A. Grigor'yan, Y. Lin, Y. Muranov, S.-T. Yau. Homologies of path complexes and digraphs. arXiv:1207.2834, 2012.",
                   "https://arxiv.org/abs/1207.2834"),
    "glmy2020": _r("A. Grigor'yan, Y. Lin, Y. Muranov, S.-T. Yau. Path complexes and their homologies. Journal of Mathematical Sciences 248(5), 564–599, 2020.",
                   "https://doi.org/10.1007/s10958-020-04897-9"),
    "chowdhury2018": _r("S. Chowdhury, F. Mémoli. Persistent path homology of directed networks. Proc. ACM-SIAM SODA 2018, 1152–1169.",
                        "https://doi.org/10.1137/1.9781611975031.75"),
    "blondel2008": _r("V. D. Blondel, J.-L. Guillaume, R. Lambiotte, E. Lefebvre. Fast unfolding of communities in large networks. J. Stat. Mech. 2008, P10008.",
                      "https://doi.org/10.1088/1742-5468/2008/10/P10008"),
    "newman2004": _r("M. E. J. Newman, M. Girvan. Finding and evaluating community structure in networks. Physical Review E 69, 026113, 2004.",
                     "https://doi.org/10.1103/PhysRevE.69.026113"),
    "fortunato2007": _r("S. Fortunato, M. Barthélemy. Resolution limit in community detection. PNAS 104(1), 36–41, 2007.",
                        "https://doi.org/10.1073/pnas.0605965104"),
    "raghavan2007": _r("U. N. Raghavan, R. Albert, S. Kumara. Near linear time algorithm to detect community structures in large-scale networks. Physical Review E 76, 036106, 2007.",
                       "https://doi.org/10.1103/PhysRevE.76.036106"),
    "girvan2002": _r("M. Girvan, M. E. J. Newman. Community structure in social and biological networks. PNAS 99(12), 7821–7826, 2002.",
                     "https://doi.org/10.1073/pnas.122653799"),
    "tarjan1972": _r("R. Tarjan. Depth-first search and linear graph algorithms. SIAM Journal on Computing 1(2), 146–160, 1972.",
                     "https://doi.org/10.1137/0201010"),
    "johnson1975": _r("D. B. Johnson. Finding all the elementary circuits of a directed graph. SIAM Journal on Computing 4(1), 77–84, 1975.",
                      "https://doi.org/10.1137/0204007"),
    "networkx": _r("A. Hagberg, D. Schult, P. Swart. Exploring network structure, dynamics, and function using NetworkX. Proc. SciPy 2008, 11–15.",
                   "https://networkx.org"),
    "shannon1948": _r("C. E. Shannon. A mathematical theory of communication. Bell System Technical Journal 27(3), 379–423, 1948.",
                      "https://doi.org/10.1002/j.1538-7305.1948.tb01338.x"),
    "conover2011": _r("M. Conover, J. Ratkiewicz, M. Francisco, B. Gonçalves, F. Menczer, A. Flammini. Political polarization on Twitter. Proc. ICWSM 2011.",
                      "https://doi.org/10.1609/icwsm.v5i1.14126"),
    "morini2021": _r("V. Morini, L. Pollacci, G. Rossetti. Toward a standard approach for echo chamber detection: Reddit case study. Applied Sciences 11(12), 5390, 2021.",
                     "https://doi.org/10.3390/app11125390"),
    "citraro2020": _r("S. Citraro, G. Rossetti. Identifying and exploiting homogeneous communities in labeled networks. Applied Network Science 5, 55, 2020.",
                      "https://doi.org/10.1007/s41109-020-00302-1"),
    "cinelli2021": _r("M. Cinelli, G. De Francisci Morales, A. Galeazzi, W. Quattrociocchi, M. Starnini. The echo chamber effect on social media. PNAS 118(9), e2023301118, 2021.",
                      "https://doi.org/10.1073/pnas.2023301118"),
    "cinelli2020": _r("M. Cinelli, G. De Francisci Morales, A. Galeazzi, W. Quattrociocchi, M. Starnini. Echo chambers on social media: a comparative analysis. arXiv:2004.09603, 2020 (bản tiền ấn phẩm của PNAS 2021).",
                      "https://arxiv.org/abs/2004.09603"),
    "quattrociocchi2016": _r("W. Quattrociocchi, A. Scala, C. R. Sunstein. Echo chambers on Facebook. SSRN Working Paper 2795110, 2016.",
                             "https://doi.org/10.2139/ssrn.2795110"),
    "rossarguedas2022": _r("A. Ross Arguedas, C. T. Robertson, R. Fletcher, R. K. Nielsen. Echo chambers, filter bubbles, and polarisation: a literature review. Reuters Institute for the Study of Journalism & The Royal Society, 2022.",
                           "https://doi.org/10.60625/risj-etxj-7k60"),
    "garimella2018": _r("K. Garimella, G. De Francisci Morales, A. Gionis, M. Mathioudakis. Quantifying controversy on social media. ACM Transactions on Social Computing 1(1), 2018.",
                        "https://doi.org/10.1145/3140565"),
    "villa2021": _r("G. Villa, G. Pasi, M. Viviani. Echo chamber detection and analysis. Social Network Analysis and Mining 11, 78, 2021.",
                    "https://doi.org/10.1007/s13278-021-00779-3"),
    "cossard2020": _r("A. Cossard, G. De Francisci Morales, K. Kalimeri, Y. Mejova, D. Paolotti, M. Starnini. Falling into the echo chamber: the Italian vaccination debate on Twitter. Proc. ICWSM 2020.",
                      "https://doi.org/10.1609/icwsm.v14i1.7285"),
    "rosvall2008": _r("M. Rosvall, C. T. Bergstrom. Maps of random walks on complex networks reveal community structure. PNAS 105(4), 1118–1123, 2008.",
                      "https://doi.org/10.1073/pnas.0706851105"),
    "karypis1998": _r("G. Karypis, V. Kumar. A fast and high quality multilevel scheme for partitioning irregular graphs. SIAM Journal on Scientific Computing 20(1), 359–392, 1998.",
                      "https://doi.org/10.1137/S1064827595287997"),
    "kernighan1970": _r("B. W. Kernighan, S. Lin. An efficient heuristic procedure for partitioning graphs. Bell System Technical Journal 49(2), 291–307, 1970.",
                        "https://doi.org/10.1002/j.1538-7305.1970.tb01770.x"),
    "kannan2004": _r("R. Kannan, S. Vempala, A. Vetta. On clusterings: good, bad and spectral. Journal of the ACM 51(3), 497–515, 2004.",
                     "https://doi.org/10.1145/990308.990313"),
    "hubert1985": _r("L. Hubert, P. Arabie. Comparing partitions. Journal of Classification 2, 193–218, 1985.",
                     "https://doi.org/10.1007/BF01908075"),
    "fosdick2018": _r("B. K. Fosdick, D. B. Larremore, J. Nishimura, J. Ugander. Configuring random graph models with fixed degree sequences. SIAM Review 60(2), 315–355, 2018.",
                      "https://doi.org/10.1137/16M1087175"),
    "mann1947": _r("H. B. Mann, D. R. Whitney. On a test of whether one of two random variables is stochastically larger than the other. Annals of Mathematical Statistics 18(1), 50–60, 1947.",
                   "https://doi.org/10.1214/aoms/1177730491"),
    "cliff1993": _r("N. Cliff. Dominance statistics: ordinal analyses to answer ordinal questions. Psychological Bulletin 114(3), 494–509, 1993.",
                    "https://doi.org/10.1037/0033-2909.114.3.494"),
    "benjamini1995": _r("Y. Benjamini, Y. Hochberg. Controlling the false discovery rate: a practical and powerful approach to multiple testing. Journal of the Royal Statistical Society B 57(1), 289–300, 1995.",
                        "https://doi.org/10.1111/j.2517-6161.1995.tb02031.x"),
    "efron1979": _r("B. Efron. Bootstrap methods: another look at the jackknife. Annals of Statistics 7(1), 1–26, 1979.",
                    "https://doi.org/10.1214/aos/1176344552"),
    "salton1988": _r("G. Salton, C. Buckley. Term-weighting approaches in automatic text retrieval. Information Processing & Management 24(5), 513–523, 1988.",
                     "https://doi.org/10.1016/0306-4573(88)90021-0"),
    "cortes1995": _r("C. Cortes, V. Vapnik. Support-vector networks. Machine Learning 20, 273–297, 1995.",
                     "https://doi.org/10.1007/BF00994018"),
    "fan2008": _r("R.-E. Fan, K.-W. Chang, C.-J. Hsieh, X.-R. Wang, C.-J. Lin. LIBLINEAR: a library for large linear classification. Journal of Machine Learning Research 9, 1871–1874, 2008.",
                  "https://www.jmlr.org/papers/v9/fan08a.html"),
    "sklearn": _r("F. Pedregosa et al. Scikit-learn: machine learning in Python. Journal of Machine Learning Research 12, 2825–2830, 2011.",
                  "https://www.jmlr.org/papers/v12/pedregosa11a.html"),
    "yin2019": _r("W. Yin, J. Hay, D. Roth. Benchmarking zero-shot text classification: datasets, evaluation and entailment approach. Proc. EMNLP-IJCNLP 2019, 3912–3921.",
                  "https://doi.org/10.18653/v1/D19-1404"),
    "lewis2020": _r("M. Lewis et al. BART: denoising sequence-to-sequence pre-training for natural language generation, translation, and comprehension. Proc. ACL 2020, 7871–7880.",
                    "https://doi.org/10.18653/v1/2020.acl-main.703"),
    "he2021": _r("P. He, J. Gao, W. Chen. DeBERTaV3: improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. arXiv:2111.09543, 2021.",
                 "https://arxiv.org/abs/2111.09543"),
    "liu2019": _r("Y. Liu et al. RoBERTa: a robustly optimized BERT pretraining approach. arXiv:1907.11692, 2019.",
                  "https://arxiv.org/abs/1907.11692"),
    "nguyen2020": _r("D. Q. Nguyen, A. T. Nguyen. PhoBERT: pre-trained language models for Vietnamese. Findings of EMNLP 2020, 1037–1042.",
                     "https://doi.org/10.18653/v1/2020.findings-emnlp.92"),
    "hf_roberta_fake": _r("Thẻ mô hình: hamzab/roberta-fake-news-classification (Hugging Face).",
                          "https://huggingface.co/hamzab/roberta-fake-news-classification"),
    "hf_phobert_fake": _r("Thẻ mô hình: Vietchemistryyy/fake-news-phobert-vietnamese (Hugging Face).",
                          "https://huggingface.co/Vietchemistryyy/fake-news-phobert-vietnamese"),
    "hf_bart_mnli": _r("Thẻ mô hình: facebook/bart-large-mnli (Hugging Face).", "https://huggingface.co/facebook/bart-large-mnli"),
    "hf_mdeberta": _r("Thẻ mô hình: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli (Hugging Face).",
                      "https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"),
    "shu2020": _r("K. Shu, D. Mahudeswaran, S. Wang, D. Lee, H. Liu. FakeNewsNet: a data repository with news content, social context, and spatiotemporal information for studying fake news on social media. Big Data 8(3), 171–188, 2020.",
                  "https://doi.org/10.1089/big.2020.0062"),
    "patwa2021": _r("P. Patwa et al. Fighting an infodemic: COVID-19 fake news dataset. CONSTRAINT 2021, CCIS 1402, 21–29.",
                    "https://doi.org/10.1007/978-3-030-73696-5_3"),
    "vfnd": _r("VFND — Vietnamese Fake News Dataset (kho dữ liệu trên GitHub).",
               "https://github.com/thanhhocse96/VFND-vietnamese-fake-news-datasets"),
    "wolpert1992": _r("D. H. Wolpert. Stacked generalization. Neural Networks 5(2), 241–259, 1992.",
                      "https://doi.org/10.1016/S0893-6080(05)80023-1"),
    "lloyd1982": _r("S. Lloyd. Least squares quantization in PCM. IEEE Transactions on Information Theory 28(2), 129–137, 1982.",
                    "https://doi.org/10.1109/TIT.1982.1056489"),
    "fruchterman1991": _r("T. M. J. Fruchterman, E. M. Reingold. Graph drawing by force-directed placement. Software: Practice and Experience 21(11), 1129–1164, 1991.",
                          "https://doi.org/10.1002/spe.4380211102"),
    "vogel1979": _r("H. Vogel. A better way to construct the sunflower head. Mathematical Biosciences 44(3–4), 179–189, 1979.",
                    "https://doi.org/10.1016/0025-5564(79)90080-4"),
    "hegselmann2002": _r("R. Hegselmann, U. Krause. Opinion dynamics and bounded confidence: models, analysis and simulation. Journal of Artificial Societies and Social Simulation 5(3), 2002.",
                         "https://www.jasss.org/5/3/2.html"),
    "vifn2025": _r("ViFN — Vietnamese Fake News Datasets. Utilizing transformer models to detect Vietnamese fake news on social media platforms. KSII Transactions on Internet and Information Systems 19(2), 2025.",
                   "https://doi.org/10.3837/tiis.2025.02.006"),
    "reintel2020": _r("D.-T. Le, X.-S. Vu, N.-D. To et al. ReINTEL: a multimodal data challenge for responsible information identification on social network sites. VLSP 2020. arXiv:2012.08895.",
                      "https://arxiv.org/abs/2012.08895"),
    "vifactcheck2025": _r("T. T. Hoa, T. Q. Duy, K. Q. Tran, K. V. Nguyen. ViFactCheck: a new benchmark dataset and methods for multi-domain news fact-checking in Vietnamese. Proc. AAAI 39(1), 308–316, 2025.",
                          "https://doi.org/10.1609/aaai.v39i1.32008"),
    "goodman1961": _r("L. A. Goodman. Snowball sampling. Annals of Mathematical Statistics 32(1), 148–170, 1961.",
                      "https://doi.org/10.1214/aoms/1177705148"),
    "gemini": _r("Google. Gemini API documentation.", "https://ai.google.dev/gemini-api/docs"),
}


NHOM_THUAT_TOAN = [
    {"id": "do_thi", "vi": "Dựng đồ thị và chia cộng đồng", "en": "Building the graph and finding communities"},
    {"id": "to_po", "vi": "Tô pô: vòng thông tin", "en": "Topology: information loops"},
    {"id": "buong", "vi": "Phát hiện buồng", "en": "Detecting chambers"},
    {"id": "ho_so", "vi": "Hồ sơ và luồng thông tin", "en": "Profiles and information flow"},
    {"id": "so_sanh", "vi": "So sánh phương pháp và kiểm chứng", "en": "Method comparison and validation"},
    {"id": "ngon_ngu", "vi": "Trí tuệ nhân tạo xử lý văn bản", "en": "Text AI"},
    {"id": "dataset", "vi": "Chuẩn bị bộ dữ liệu", "en": "Preparing datasets"},
]


def _a(id_, nhom, ten, dung_o, cach, cong_thuc=(), nguon=()):
    return {"id": id_, "nhom": nhom, "ten": {"vi": ten[0], "en": ten[1]}, "dung_o": {"vi": dung_o[0], "en": dung_o[1]},
            "cach": {"vi": list(cach[0]), "en": list(cach[1])},
            "cong_thuc": [{"f": f, "vi": vi, "en": en} for f, vi, en in cong_thuc], "nguon": list(nguon)}


ALGORITHMS: list[dict] = [
    _a("huong_canh", "do_thi", ("Chuẩn hoá hướng cạnh", "Edge-direction normalisation"),
       ("Bước 1 của quy trình phân tích (trang Sơ đồ mạng).", "Pipeline step 1 (Network map page)."),
       (["Hệ thống cần cạnh u → v mang nghĩa “u tương tác với nội dung của v”. Một số bộ dữ liệu ghi ngược (tác giả → người đăng lại).",
         "Với mỗi sự kiện có từ 4 người, đếm số người không ai trỏ tới (bậc vào 0) và số người không trỏ tới ai (bậc ra 0). "
         "Cây lan truyền ghi đúng chiều có nhiều người bậc vào 0 (người đăng lại) và ít người bậc ra 0 (tác giả gốc).",
         "Mỗi sự kiện bỏ một phiếu. Khi có từ 20 phiếu và từ 70% phiếu cho rằng dữ liệu ghi ngược thì đảo cột nguồn ↔ đích."],
        ["The system needs an edge u → v to mean “u interacted with v's content”. Some datasets record it the other way (author → reposter).",
         "For every event with at least 4 users, count users nobody points to (in-degree 0) and users who point to nobody (out-degree 0). "
         "A correctly oriented cascade has many in-degree-0 users (reposters) and few out-degree-0 users (original authors).",
         "Each event casts one vote. With at least 20 votes and at least 70% saying the data is reversed, source and target columns are swapped."]),
       [("phiếu “đúng chiều” ⇔ n_vào0 ≥ 2·n_ra0 ;  phiếu “ngược” ⇔ n_ra0 ≥ 2·n_vào0",
         "n_vào0, n_ra0: số người có bậc vào 0, bậc ra 0 trong sự kiện.",
         "n_vào0, n_ra0: number of users with in-degree 0 and out-degree 0 in the event.")]),
    _a("dung_do_thi", "do_thi", ("Dựng đồ thị có hướng có trọng số", "Building the weighted directed graph"),
       ("Bước 2 của quy trình phân tích; mọi trang phân tích dùng chung đồ thị này.", "Pipeline step 2; every analysis page uses this graph."),
       (["Mỗi dòng dữ liệu (nguồn, đích, sự kiện, nhãn) thành một cạnh có hướng. Các dòng trùng cặp (nguồn, đích) gộp thành một cạnh, "
         "trọng số = số dòng, kèm danh sách sự kiện và nhãn.",
         "Mỗi người được gắn “mức tiếp xúc tin giả” = tỉ lệ nhãn giả trên mọi tương tác họ tham gia (cả vào lẫn ra)."],
        ["Each data row (source, target, event, label) becomes a directed edge. Rows with the same (source, target) pair are merged "
         "into one edge whose weight is the number of rows, keeping the list of events and labels.",
         "Each user gets a “fake-news exposure” = the share of fake labels among all interactions they take part in (incoming and outgoing)."]),
       [("w(u, v) = số dòng có nguồn u, đích v", "Trọng số cạnh.", "Edge weight (number of rows with source u and target v)."),
        ("tiếp_xúc_tin_giả(u) = số tương tác mang nhãn giả của u / số tương tác của u", "Tính trên cạnh vào và cạnh ra của u.",
         "Fake exposure: fake interactions of u / all interactions of u, over incoming and outgoing edges.")],
       ["networkx"]),
    _a("louvain", "do_thi", ("Louvain — chia cộng đồng", "Louvain — community detection"),
       ("Bước 3 của quy trình phân tích. Là cách chia cộng đồng mặc định của EchoScope.", "Pipeline step 3. EchoScope's default way of finding communities."),
       (["Bỏ hướng cạnh, rồi tìm cách chia làm độ mô-đun lớn nhất: ban đầu mỗi người là một cộng đồng; lần lượt chuyển từng người sang "
         "cộng đồng của hàng xóm nếu độ mô-đun tăng; khi không tăng được nữa thì gộp mỗi cộng đồng thành một “siêu đỉnh” và lặp lại.",
         "EchoScope chạy Louvain riêng cho từng thành phần liên thông rồi ghép kết quả, để các cụm nhỏ nhưng dày không bị gộp mất khi bộ dữ liệu "
         "ghép từ nhiều nguồn rời nhau (giới hạn độ phân giải của độ mô-đun).",
         "Thứ tự đỉnh và hạt giống (42) được cố định nên chạy lại cho cùng kết quả. Thành phần chỉ 1–2 người được giữ nguyên thành một cộng đồng."],
        ["Edge directions are dropped, then the split with the highest modularity is sought: each user starts as their own community; "
         "users are moved one by one to a neighbour's community when modularity increases; when no move helps, each community is "
         "collapsed into a “super-node” and the process repeats.",
         "EchoScope runs Louvain separately on each connected component and joins the results, so small dense clusters are not merged "
         "away when a dataset combines several disconnected sources (the resolution limit of modularity).",
         "Node order and the seed (42) are fixed so re-runs give the same result. Components of 1–2 users are kept as one community."]),
       [("Q = (1 / 2m) · Σᵢⱼ [ Aᵢⱼ − kᵢ·kⱼ / 2m ] · δ(cᵢ, cⱼ)",
         "Độ mô-đun. Aᵢⱼ: trọng số cạnh i–j; kᵢ: bậc có trọng số của i; m: tổng trọng số cạnh; δ = 1 khi i, j cùng cộng đồng.",
         "Modularity. Aᵢⱼ: weight of edge i–j; kᵢ: weighted degree of i; m: total edge weight; δ = 1 when i and j share a community.")],
       ["blondel2008", "newman2004", "fortunato2007"]),
    _a("lpa", "do_thi", ("Lan truyền nhãn", "Label Propagation"),
       ("Trang So sánh phương pháp: thay riêng bước chia cộng đồng; cũng là bước chia cộng đồng của phương pháp CON.",
        "Method comparison page: replaces only the community step; also the community step of the CON method."),
       (["Mỗi người bắt đầu với một nhãn riêng. Lặp lại: mỗi người (theo thứ tự ngẫu nhiên) nhận nhãn xuất hiện nhiều nhất trong hàng xóm, "
         "hoà thì chọn ngẫu nhiên.",
         "Dừng khi mọi người đã mang nhãn chiếm đa số quanh mình. Những người cùng nhãn là một cộng đồng. Hạt giống cố định (42)."],
        ["Every user starts with their own label. Repeatedly, each user (in random order) takes the label that is most frequent among "
         "their neighbours, ties broken at random.",
         "It stops when everyone carries the majority label of their neighbourhood. Users sharing a label form a community. Fixed seed (42)."]),
       [("nhãn(v) ← argmaxₗ Σ_{u ∈ N(v), nhãn(u) = l} w(u, v)", "N(v): hàng xóm của v trên đồ thị đã bỏ hướng.",
         "label(v) ← the label with the largest total weight among v's neighbours N(v) in the undirected graph.")],
       ["raghavan2007"]),
    _a("girvan_newman", "do_thi", ("Girvan–Newman", "Girvan–Newman"),
       ("Trang So sánh phương pháp (thay bước chia cộng đồng). Chỉ chạy khi đồ thị có tối đa 400 người vì rất chậm.",
        "Method comparison page (replaces the community step). Only runs on graphs of at most 400 users because it is very slow."),
       (["Tính độ trung gian của mọi cạnh: số đường đi ngắn nhất giữa các cặp người đi qua cạnh đó.",
         "Xoá cạnh có độ trung gian cao nhất, tính lại, lặp cho tới khi đồ thị tách thêm một mảnh. Mỗi lần tách cho một cách chia mới.",
         "EchoScope thử tối đa 6 lần tách đầu tiên và giữ cách chia có độ mô-đun cao nhất."],
        ["Compute the betweenness of every edge: the number of shortest paths between pairs of users that pass through it.",
         "Remove the edge with the highest betweenness, recompute, and repeat until the graph splits into one more piece. Each split gives a new partition.",
         "EchoScope tries the first 6 splits at most and keeps the partition with the highest modularity."]),
       [("B(e) = Σ_{s ≠ t} σₛₜ(e) / σₛₜ", "σₛₜ: số đường ngắn nhất từ s tới t; σₛₜ(e): số đường trong đó đi qua cạnh e.",
         "σₛₜ: number of shortest paths from s to t; σₛₜ(e): those passing through edge e.")],
       ["girvan2002", "newman2004"]),
    _a("path_homology", "to_po", ("Directed Path Homology — Betti₀, Betti₁", "Directed Path Homology — Betti₀, Betti₁"),
       ("Bước 4–5 của quy trình phân tích (toàn đồ thị và từng cộng đồng); điều kiện nhóm số 4; chỉ số P5.",
        "Pipeline steps 4–5 (whole graph and each community); group condition 4; indicator P5."),
       (["Đồ thị có hướng được xem như một chuỗi không gian: đỉnh (bậc 0), cạnh (bậc 1) và các 2-đường a → b → c “được phép” (bậc 2). "
         "Betti₁ đếm số vòng có hướng độc lập mà không phải là biên của phần bậc 2.",
         "Phần bậc 2 (Ω₂) được dựng trực tiếp: tam giác a → b → c có cạnh tắt a → c; hình vuông là hiệu hai 2-đường cùng đầu cùng cuối "
         "khi không có cạnh tắt; riêng biến thể chính quy thêm 2-đường a → b → a cho mỗi cặp hai chiều.",
         "Hạng của ∂₂ tính bằng khử Gauss thưa trên trường hữu hạn GF(2³¹ − 1). Hệ số chỉ là ±1 nên hạng trùng với hạng trên số hữu tỉ.",
         "Giới hạn: tính tới bậc 2. Đồ thị trên 200.000 cạnh hoặc khoảng 2 triệu 2-đường thì trả về Z₁ làm cận trên của Betti₁ và ghi rõ là xấp xỉ.",
         "Betti₁ không đổi khi đảo hướng toàn bộ cạnh."],
        ["The directed graph is treated as a chain of spaces: nodes (degree 0), edges (degree 1) and the “allowed” 2-paths a → b → c (degree 2). "
         "Betti₁ counts independent directed loops that are not boundaries of the degree-2 part.",
         "The degree-2 part (Ω₂) is built directly: a triangle a → b → c with the shortcut a → c; a square is the difference of two 2-paths "
         "with the same ends when there is no shortcut; the regular variant also adds the 2-path a → b → a for each two-way pair.",
         "The rank of ∂₂ is computed by sparse Gaussian elimination over the finite field GF(2³¹ − 1). Coefficients are only ±1, so the rank equals the rational rank.",
         "Limits: computed up to degree 2. For graphs above 200,000 edges or about 2 million 2-paths, Z₁ is returned as an upper bound of Betti₁ and flagged as approximate.",
         "Betti₁ is unchanged when all edges are reversed."]),
       [("∂₁(a, b) = (b) − (a)", "Biên của một cạnh.", "Boundary of an edge."),
        ("∂₂(a, b, c) = (b, c) − (a, c) + (a, b)", "Biên của một 2-đường. Ở biến thể chính quy, số hạng suy biến (a, a) bị bỏ nên ∂₂(a, b, a) = (b, a) + (a, b).",
         "Boundary of a 2-path. In the regular variant the degenerate term (a, a) is dropped, so ∂₂(a, b, a) = (b, a) + (a, b)."),
        ("β₀ = số thành phần liên thông yếu ;  rank ∂₁ = n − β₀", "n: số đỉnh.", "β₀ = number of weakly connected components; n: number of nodes."),
        ("Z₁ = m − rank ∂₁ ;  β₁ = Z₁ − rank ∂₂|Ω₂", "m: số cạnh; Z₁: số vòng độc lập; rank ∂₂: số vòng bị lấp.",
         "m: number of edges; Z₁: independent loops; rank ∂₂: loops that are filled.")],
       ["glmy2012", "glmy2020", "chowdhury2018"]),
    _a("scc", "to_po", ("Thành phần liên thông mạnh (SCC)", "Strongly connected components (SCC)"),
       ("Điều kiện nhóm số 3; đầu vào của P5 và P6.", "Group condition 3; input to P5 and P6."),
       (["Duyệt theo chiều sâu một lần (thuật toán Tarjan) để tìm các nhóm mà mọi người đều đi tới được nhau theo chiều cạnh.",
         "Vòng thông tin chỉ có thể nằm trong một SCC, nên chỉ những SCC từ 3 người mới được xét tiếp."],
        ["One depth-first traversal (Tarjan's algorithm) finds the groups in which every user can reach every other along edge directions.",
         "An information loop can only lie inside an SCC, so only SCCs of 3 or more users are examined further."]),
       [("tỉ_lệ_SCC(C) = |SCC lớn nhất của C| / |C|", "C: tập thành viên của cộng đồng.", "C: the members of the community.")],
       ["tarjan1972", "networkx"]),
    _a("chu_trinh", "to_po", ("Liệt kê vòng và kiểm tra vòng không bị lấp", "Enumerating loops and testing whether they are filled"),
       ("Chỉ số P5, vòng tiêu biểu của buồng, vòng đi qua một người, luồng cộng đồng.",
        "Indicator P5, representative loops of a chamber, loops through a user, community flow."),
       (["Trong mỗi SCC ≥ 3 người, liệt kê các chu trình đơn có hướng dài 3–6 (hàm simple_cycles của NetworkX, dựa trên thuật toán Johnson). "
         "Liệt kê lười và dừng sớm khi mọi người đã có bằng chứng, hoặc khi chạm 2.000 chu trình.",
         "Mỗi vòng được viết thành một vectơ trên các cạnh. Vòng “không bị lấp” khi vectơ đó không nằm trong không gian sinh bởi biên "
         "của Ω₂. Cơ sở của không gian này được khử Gauss một lần cho cả cộng đồng rồi dùng lại cho mọi vòng.",
         "Ba mức chính xác theo kích thước cộng đồng: ≤ 300 người kiểm tra không bị lấp (mức c); ≤ 2.000 người chỉ kiểm tra nằm trên vòng (mức b); "
         "lớn hơn nữa chỉ kiểm tra thuộc SCC ≥ 3 (mức a)."],
        ["Inside each SCC of ≥ 3 users, simple directed cycles of length 3–6 are enumerated (NetworkX simple_cycles, based on Johnson's algorithm). "
         "Enumeration is lazy and stops early once every user has evidence, or at 2,000 cycles.",
         "Each loop is written as a vector over edges. A loop is “unfilled” when that vector is not in the span of the boundaries of Ω₂. "
         "A basis of this space is reduced once per community and reused for every loop.",
         "Three precision levels by community size: ≤ 300 users test for unfilled loops (level c); ≤ 2,000 users only test being on a loop (level b); "
         "larger ones only test membership of an SCC ≥ 3 (level a)."]),
       [("vòng γ không bị lấp ⇔ γ ∉ im ∂₂", "γ: tổng các cạnh của vòng; im ∂₂: không gian sinh bởi biên của tam giác, hình vuông (và cặp hai chiều).",
         "γ: the sum of the loop's edges; im ∂₂: the span of boundaries of triangles, squares (and two-way pairs).")],
       ["johnson1975", "glmy2012", "networkx"]),
    _a("dieu_kien_nhom", "buong", ("Năm điều kiện nhóm và ngưỡng phân vị", "The five group conditions and percentile thresholds"),
       ("Bước 5 của quy trình phân tích; bảng “Các cộng đồng” ở trang Sơ đồ mạng; trang Buồng âm vang.",
        "Pipeline step 5; the “Communities” table on the Network map page; the Echo chambers page."),
       (["Với mỗi cộng đồng từ 3 thành viên, tính 5 số đo: mật độ nội bộ, liên kết ra ngoài, tỉ lệ SCC lớn nhất, Betti₁, và tỷ lệ tin giả "
         "(hoặc độ đồng nhất quan điểm khi bộ dữ liệu có cột lập trường).",
         "Ngưỡng không đặt cứng mà lấy theo phân vị p (mặc định 70) trên chính các cộng đồng của bộ dữ liệu; riêng liên kết ra ngoài cần “thấp” nên lấy phân vị 100 − p.",
         "Cộng đồng đạt cả 5 điều kiện mới qua vòng này. Số cạnh trong/ngoài của mọi cộng đồng được đếm bằng một lần duyệt cạnh."],
        ["For each community of at least 3 members, 5 measures are computed: internal density, outside links, largest-SCC ratio, Betti₁, "
         "and fake ratio (or stance homogeneity when the dataset has stance columns).",
         "Thresholds are not hard-coded: they are the p-th percentile (70 by default) over the dataset's own communities; outside links must be “low”, so the (100 − p)-th percentile is used.",
         "A community passes this stage only if it meets all 5 conditions. Inside/outside edge counts of all communities are obtained in one pass over the edges."]),
       [("① mật_độ = m_trong / (n·(n − 1)) > α", "m_trong: số cạnh giữa các thành viên; n: số thành viên.", "m_trong: edges among members; n: number of members."),
        ("② liên_kết_ngoài = m_ngoài / (m_trong + m_ngoài) < β", "m_ngoài: số cạnh có đúng một đầu trong cộng đồng.", "m_ngoài: edges with exactly one end in the community."),
        ("③ |SCC lớn nhất| / n > γ_scc", "", ""),
        ("④ β₁ > γ", "Betti₁ của đồ thị con trên các thành viên.", "Betti₁ of the subgraph on the members."),
        ("⑤ tỷ_lệ_tin_giả > δ   hoặc   đồng_nhất_quan_điểm ≥ δ", "Tỷ lệ tin giả: trung bình mức tiếp xúc tin giả của thành viên.",
         "Fake ratio: mean fake exposure of the members; or stance homogeneity."),
        ("α, γ_scc, γ, δ = phân vị p ;  β = phân vị (100 − p)", "Tính trên các cộng đồng ≥ 3 thành viên.", "Computed over communities of ≥ 3 members.")],
       ["cinelli2020", "quattrociocchi2016", "rossarguedas2022"]),
    _a("chi_so_ca_nhan", "buong", ("Chấm điểm từng người: P1–P6 và ngưỡng kép", "Scoring each user: P1–P6 and the double threshold"),
       ("Bước 6 của quy trình phân tích; thẻ hồ sơ người dùng ở trang Sơ đồ mạng và trang Tra tài khoản.",
        "Pipeline step 6; the user card on the Network map page and the Look up account page."),
       (["Mỗi người có từ 2 tương tác được tính 6 chỉ số trong [0, 1]; càng cao càng khép kín. Chỉ số không tính được thì để trống, không coi là 0.",
         "P1–P4 và P6 là thống kê mạng thông thường. P5 dùng đồng điều đường: người đó có nằm trên một vòng không bị lấp hay không.",
         "Một chỉ số “đạt” khi qua ngưỡng kép: ≥ phân vị 70 của bộ dữ liệu (chỉ dùng khi có từ 20 giá trị) và ≥ sàn tuyệt đối "
         "(P1 0,5; P2 0,6; P3 0,7; P4 0,5; P6 0,5).",
         "Người “tự đạt cá nhân” khi P5 = 1 và có ít nhất 3 chỉ số đạt."],
        ["Every user with at least 2 interactions gets 6 indicators in [0, 1]; higher means more closed. An indicator that cannot be computed is left empty, never set to 0.",
         "P1–P4 and P6 are ordinary network statistics. P5 uses path homology: whether the user is on an unfilled loop.",
         "An indicator passes the double threshold when it is ≥ the dataset's 70th percentile (only used with at least 20 values) and ≥ an absolute floor "
         "(P1 0.5; P2 0.6; P3 0.7; P4 0.5; P6 0.5).",
         "A user “qualifies individually” when P5 = 1 and at least 3 indicators pass."]),
       [("P1 = w_trong(u) / w(u)", "Trọng số cạnh vào + ra của u tới người cùng cộng đồng, chia tổng trọng số cạnh vào + ra.",
         "Weight of u's in+out edges to users of the same community, over the total weight of u's in+out edges."),
        ("P2 = 1 − |CĐ_thực_tế(u)| / |CĐ_khả_dĩ(u)|", "Cộng đồng khác mà u lấy tin, trên cộng đồng khác u với tới trong 2 bước.",
         "Other communities u gets news from, over other communities reachable within 2 hops."),
        ("P3 = n_phe_chủ(u) / n_có_phe(u)", "Số tương tác thuộc phe u tương tác nhiều nhất, trên số tương tác có phe.",
         "Interactions on u's most frequent side, over interactions that have a side."),
        ("P4 = 1 − H(u) / ln T ,  H(u) = − Σₜ pₜ · ln pₜ", "pₜ: tỉ lệ tương tác của u thuộc chủ đề t; T: số chủ đề của bộ dữ liệu.",
         "pₜ: share of u's interactions on topic t; T: number of topics in the dataset."),
        ("P5 = 1 ⇔ u nằm trên một vòng dài 3–6 không bị lấp", "Xem mục “Liệt kê vòng và kiểm tra vòng không bị lấp”.", "See “Enumerating loops and testing whether they are filled”."),
        ("P6 = w_ra_cùng_SCC(u) / w_ra(u)", "Trọng số cạnh ra của u tới người cùng SCC ≥ 3 và cùng cộng đồng, trên tổng trọng số cạnh ra.",
         "Weight of u's out-edges to users in the same SCC ≥ 3 and community, over the total weight of u's out-edges."),
        ("đạt(X) ⇔ X ≥ phân_vị₇₀(X) và X ≥ sàn(X)", "Ngưỡng kép.", "The double threshold."),
        ("điểm(u) = ( Σ X tính được + 1,5·P5 ) / ( số X tính được + 1,5 )", "Điểm cá nhân, dùng để sắp xếp.", "Individual score, used for ranking.")],
       ["shannon1948", "glmy2012"]),
    _a("dieu_kien_6", "buong", ("Điều kiện 6 và sáu nhãn cá nhân", "Condition 6 and the six individual labels"),
       ("Bước 7 của quy trình phân tích; màu “nhãn cá nhân” trên sơ đồ; bảng thành viên của buồng.",
        "Pipeline step 7; the “individual label” colours on the graph; a chamber's member table."),
       (["Điều kiện 6: trong số thành viên đủ dữ liệu của cộng đồng, ít nhất 50% tự đạt cá nhân và có ít nhất 3 người tự đạt.",
         "Buồng = đạt 5 điều kiện nhóm và điều kiện 6.",
         "Gán nhãn theo thứ tự ưu tiên cố định: Thiếu dữ liệu → Lõi buồng (thuộc buồng và tự đạt) → Rìa buồng (thuộc buồng, không tự đạt) → "
         "Bong bóng cá nhân (tự đạt, không thuộc buồng) → Đứng cạnh buồng (≥ 2 hàng xóm và ≥ 50% là lõi) → Ngoài buồng."],
        ["Condition 6: among the community's members with enough data, at least 50% qualify individually and at least 3 users qualify.",
         "Chamber = the 5 group conditions and condition 6.",
         "Labels are assigned in a fixed order of priority: Not enough data → Chamber core (in a chamber and qualifies) → Chamber periphery (in a chamber, does not qualify) → "
         "Personal filter bubble (qualifies, not in a chamber) → Chamber-adjacent (≥ 2 neighbours, ≥ 50% of them cores) → Outside."]),
       [("ĐK6 ⇔ n_tự_đạt / n_đủ_dữ_liệu ≥ ρ  và  n_tự_đạt ≥ 3", "ρ = 0,5 theo mặc định.", "ρ = 0.5 by default."),
        ("buồng ⇔ ① ∧ ② ∧ ③ ∧ ④ ∧ ⑤ ∧ ĐK6", "", "")]),
    _a("dau_hieu", "buong", ("Cộng đồng có dấu hiệu buồng", "Communities with chamber signals"),
       ("Trang Buồng âm vang (mục “Cộng đồng có dấu hiệu”), nút “Dấu hiệu buồng” trên sơ đồ.",
        "Echo chambers page (“Communities with signals”), the “Chamber signals” button on the graph."),
       (["Với cộng đồng chưa là buồng, đếm số mục còn thiếu trong 5 điều kiện nhóm và điều kiện 6, kèm khoảng cách tới ngưỡng của từng mục.",
         "Được đánh dấu khi thiếu tối đa 1 mục và qua hai cổng bắt buộc: Betti₁ ≥ 1 (có vòng thật, không phải cận trên) và có ít nhất 3 người nằm trên vòng.",
         "Việc đánh dấu không thay đổi kết luận buồng."],
        ["For a community that is not a chamber, count how many of the 5 group conditions and condition 6 are missing, with the distance to each threshold.",
         "It is flagged when at most 1 item is missing and two mandatory gates pass: Betti₁ ≥ 1 (a real loop, not an upper bound) and at least 3 users on a loop.",
         "Flagging never changes the chamber conclusion."]),
       [("dấu_hiệu ⇔ số_mục_thiếu ≤ 1  ∧  β₁ ≥ 1  ∧  n_P5 ≥ 3", "n_P5: số thành viên có P5 = 1.", "n_P5: number of members with P5 = 1.")]),
    _a("ho_so_buong", "ho_so", ("Hồ sơ buồng: ba chỉ số cô lập, cổng vào, khởi phát, khuếch đại", "Chamber profile: three isolation indices, gateways, originators, amplifiers"),
       ("Trang Buồng âm vang, khi mở một buồng.", "Echo chambers page, when a chamber is opened."),
       (["Cô lập khỏi cộng đồng khác: lấy 1 − liên kết ra ngoài, so với trung vị của các cộng đồng cùng cỡ (0,5–2 lần kích thước). "
         "Liệt kê thêm các cộng đồng ở gần (trong 2 bước) mà không thành viên nào lấy tin.",
         "Cô lập khỏi tin trái chiều: so tỉ lệ tương tác trái phe của thành viên với tỉ lệ đó trên toàn bộ dữ liệu. Ẩn khi bộ dữ liệu có dưới 5% tin trái chiều.",
         "Cô lập khỏi chủ đề khác: phần chủ đề của bộ dữ liệu mà thành viên không có từ 3 tương tác trở lên.",
         "Cổng vào: thành viên có tương tác với nội dung ngoài buồng. Khởi phát: tác giả gốc được nhiều thành viên tương tác nhất. "
         "Khuếch đại: thành viên có nhiều khán giả trong buồng nhất.",
         "Từ khoá: cụm 1–2 từ có TF-IDF trung bình trong buồng cao hơn ngoài buồng nhiều nhất (cần từ 50 dòng có nội dung).",
         "Vấn đề đang bàn: gộp bài giống hệt (trọng số = số lần xuất hiện), chấm điểm cụm 1–3 từ bằng TF-IDF trong buồng trừ ngoài buồng "
         "(tiếng Việt chỉ lấy cụm từ 2 âm tiết). Lần lượt lấy cụm điểm cao nhất làm gốc một vấn đề nếu nó có trong ít nhất 5% bài của buồng "
         "và quá nửa số bài đó chưa thuộc vấn đề trước; tối đa 4 vấn đề. Bài tiêu biểu là bài gần tâm nhóm nhất (cosine). Cần từ 30 dòng có nội dung."],
        ["Isolation from other communities: 1 − outside links, compared with the median of communities of similar size (0.5–2× the size). "
         "Nearby communities (within 2 hops) that no member gets news from are also listed.",
         "Isolation from opposing news: members' share of opposing-side interactions compared with that share over the whole dataset. Hidden when under 5% of the dataset is opposing news.",
         "Isolation from other topics: the part of the dataset's topics for which members have fewer than 3 interactions.",
         "Gateways: members who interact with content from outside. Originators: original authors that most members interact with. "
         "Amplifiers: members with the largest audience inside the chamber.",
         "Keywords: 1–2-word phrases whose mean TF-IDF inside the chamber exceeds that outside by the most (needs at least 50 rows with content).",
         "Issues discussed: identical posts are merged (weight = number of occurrences) and 1–3-word phrases are scored by TF-IDF inside minus outside "
         "(Vietnamese uses phrases of at least 2 syllables). The highest-scoring phrase becomes the anchor of an issue if it appears in at least 5% of the chamber's posts "
         "and more than half of those posts are not yet in an earlier issue; at most 4 issues. Representative posts are the closest to the group centre (cosine). Needs at least 30 rows with content."]),
       [("cô_lập_cộng_đồng = 1 − liên_kết_ngoài", "", ""),
        ("cô_lập_tin_trái_chiều = clip( 1 − trái_buồng / trái_nền , 0, 1 )", "trái_buồng, trái_nền: tỉ lệ tương tác trái phe của thành viên và của toàn bộ dữ liệu.",
         "trái_buồng, trái_nền: opposing-side share among members' interactions and over the whole dataset."),
        ("cô_lập_chủ_đề = 1 − (số chủ đề có ≥ 3 tương tác của thành viên) / T", "T: số chủ đề của bộ dữ liệu.", "T: number of topics in the dataset."),
        ("điểm_từ_khoá(w) = TF-IDF_tb_trong(w) − TF-IDF_tb_ngoài(w)", "", "Keyword score: mean TF-IDF inside minus mean TF-IDF outside.")],
       ["salton1988"]),
    _a("luong_nguoi", "ho_so", ("Luồng thông tin tới một người", "Information flow to one user"),
       ("Nút “Hiện luồng thông tin” ở trang Sơ đồ mạng; trang Tra tài khoản.",
        "The “Show information flow” button on the Network map page; the Look up account page."),
       (["Đường vào: với mỗi sự kiện người đó tham gia, tìm kiếm theo chiều rộng (BFS) theo chiều cạnh từ người đó tới tác giả gốc, rồi đảo lại để "
         "hiển thị theo chiều thông tin (tác giả gốc → … → người đó).",
         "Cổng: người trong buồng mà qua đó tin từ ngoài tới được người này. Vòng qua người này: các vòng khép kín quay về chính họ, tìm bằng "
         "duyệt theo chiều sâu có giới hạn độ dài, xếp theo số lần lặp lại.",
         "Mốc cô lập: trượt một cửa sổ 5 tương tác theo thời gian; mốc là lúc 3 cửa sổ liên tiếp đều có tỉ lệ tương tác nội bộ và tỉ lệ cùng phe ≥ 0,7. "
         "Cần thời gian thật và từ 15 tương tác.",
         "Câu tóm tắt được ghép từ mẫu câu cố định theo số liệu, không do máy sinh tự do."],
        ["Inbound routes: for each event the user takes part in, a breadth-first search (BFS) follows edges from the user to the original author, "
         "then the route is reversed to read in the direction of information (original author → … → the user).",
         "Gateways: chamber members through whom outside news reaches this user. Loops through the user: closed loops returning to them, found by "
         "a depth-limited depth-first search and ranked by how often they repeat.",
         "Isolation point: a window of 5 interactions slides over time; the point is when 3 consecutive windows all have in-community share and same-side share ≥ 0.7. "
         "Needs real timestamps and at least 15 interactions.",
         "The summary sentence is assembled from fixed templates filled with the numbers; it is not free AI-generated text."]),
       [("số_lần_lặp(vòng) = min trọng số các cạnh của vòng", "", "Repetitions of a loop = the minimum weight of its edges.")]),
    _a("luong_cong_dong", "ho_so", ("Luồng thông tin trong một cộng đồng", "Information flow inside a community"),
       ("Nút “Luồng cả cộng đồng” và bảng cộng đồng ở trang Sơ đồ mạng.", "The “Whole-community flow” button and the community table on the Network map page."),
       (["Mọi cạnh được đổi sang chiều thông tin (người có nội dung → người nhận).",
         "Vai trò: nguồn tin ban đầu (là tác giả gốc của ít nhất một sự kiện và không nhận tin từ ai trong cộng đồng); phát tán & nhận; chỉ phát tán; chỉ nhận.",
         "Loại tin trên mỗi cạnh theo nhãn các dòng tạo nên cạnh. Vòng khép kín của cộng đồng lấy từ bước kiểm tra vòng không bị lấp."],
        ["Every edge is turned to the direction of information (content owner → receiver).",
         "Roles: original source (original author of at least one event who receives from nobody in the community); spreads & receives; spreads only; receives only.",
         "The news type of each edge comes from the labels of the rows that form it. The community's closed loops come from the unfilled-loop test."]),
       [("cạnh tin giả ⇔ tỷ lệ tin giả ≥ 60% ;  tin thật ⇔ ≤ 40% ;  còn lại: hỗn hợp", "", "Fake edge ⇔ fake-news rate ≥ 60%; real ⇔ ≤ 40%; otherwise mixed.")]),
    _a("bo_cuc", "ho_so", ("Bố cục sơ đồ mạng", "Graph layout"),
       ("Bước 9 của quy trình phân tích; sơ đồ ở trang Sơ đồ mạng (vẽ tối đa 2.000 người).", "Pipeline step 9; the graph on the Network map page (at most 2,000 users drawn)."),
       (["Chọn người hiển thị: chia hạn mức theo cộng đồng, ưu tiên buồng và cộng đồng có dấu hiệu; trong mỗi cộng đồng lấy người bậc cao nhất.",
         "Mỗi cộng đồng là một vòng tròn; các vòng xếp theo đường xoắn ốc không chồng nhau, cộng đồng lớn ở giữa.",
         "Trong mỗi vòng: tối đa 250 người thì dùng bố cục lực–lò xo (Fruchterman–Reingold); nhiều hơn thì xếp kiểu hoa hướng dương theo góc vàng, người bậc cao ở tâm.",
         "Toạ độ tính sẵn ở máy chủ nên trình duyệt chỉ việc vẽ."],
        ["Choosing who to draw: the budget is split by community, favouring chambers and communities with signals; inside each community the highest-degree users are taken.",
         "Each community is a circle; circles are placed along a spiral without overlap, large communities in the middle.",
         "Inside a circle: up to 250 users use a force-directed layout (Fruchterman–Reingold); more than that use a sunflower arrangement by the golden angle, high-degree users at the centre.",
         "Coordinates are computed on the server so the browser only has to draw."]),
       [("θₖ = k · π·(3 − √5) ,  rₖ ∝ √k", "Vị trí người thứ k trong bố cục hoa hướng dương.", "Position of the k-th user in the sunflower arrangement.")],
       ["fruchterman1991", "vogel1979"]),
    _a("do_nghieng", "so_sanh", ("Độ nghiêng, độ thuần, độ dẫn", "Leaning, purity, conductance"),
       ("Trang So sánh phương pháp — dùng chung cho các phương pháp trong nghiên cứu.", "Method comparison page — shared by the methods from the literature."),
       (["Mỗi tương tác mang dấu +1 hoặc −1 (tin giả / tin thật, hoặc hai lập trường phổ biến nhất). Độ nghiêng của một người là trung bình dấu trên các tương tác họ tham gia.",
         "Độ thuần của một cộng đồng là tỉ lệ thành viên mang nhãn chiếm đa số. Độ dẫn đo phần liên kết bị cắt ra ngoài."],
        ["Each interaction carries +1 or −1 (fake / real news, or the two most common stances). A user's leaning is the mean sign over the interactions they take part in.",
         "A community's purity is the share of members with the majority label. Conductance measures the share of links cut towards the outside."]),
       [("xᵢ = (1 / nᵢ) · Σ lₖ ,  lₖ ∈ {+1, −1}", "nᵢ: số tương tác có dấu mà i tham gia.", "nᵢ: number of signed interactions user i takes part in."),
        ("độ_thuần(C) = max_l |{i ∈ C : nhãn(i) = l}| / |{i ∈ C có nhãn}|", "", ""),
        ("φ(C) = cut(C, V∖C) / min( vol(C), vol(V∖C) )", "cut: trọng số cạnh nối C với bên ngoài; vol: tổng bậc có trọng số.",
         "cut: weight of edges between C and the rest; vol: total weighted degree.")],
       ["kannan2004", "morini2021"]),
    _a("pp_con", "so_sanh", ("CON — Conover et al. (2011)", "CON — Conover et al. (2011)"),
       ("Trang So sánh phương pháp.", "Method comparison page."),
       (["Chia cộng đồng bằng lan truyền nhãn trên đồ thị đã bỏ hướng.",
         "Cộng đồng từ 3 người là buồng khi phía chiếm đa số (theo dấu độ nghiêng) đạt từ 0,7 trong số người có độ nghiêng. "
         "Bài gốc không nêu ngưỡng; 0,7 lấy theo MPR."],
        ["Communities are found with Label Propagation on the undirected graph.",
         "A community of at least 3 users is a chamber when the majority side (by sign of leaning) reaches 0.7 among users with a leaning. "
         "The original paper gives no threshold; 0.7 follows MPR."]),
       [("buồng ⇔ |C| ≥ 3 và purity_dấu(C) ≥ 0,7", "", "Chamber ⇔ |C| ≥ 3 and sign-purity(C) ≥ 0.7.")],
       ["conover2011", "raghavan2007"]),
    _a("pp_mpr", "so_sanh", ("MPR — Morini, Pollacci & Rossetti (2021)", "MPR — Morini, Pollacci & Rossetti (2021)"),
       ("Trang So sánh phương pháp.", "Method comparison page."),
       (["Mỗi người nhận nhãn −, trung lập hoặc + theo độ nghiêng (đổi về thang 0–1: ≤ 0,3 là −, ≥ 0,7 là +).",
         "Chia cộng đồng bằng Eva, thuật toán kiểu Louvain cân bằng giữa độ mô-đun và độ thuần nhãn. Khi máy thiếu gói cdlib thì thay bằng Louvain và ghi rõ.",
         "Cộng đồng là buồng khi nhãn chiếm đa số là − hoặc +, độ thuần > 0,7 và độ dẫn ≤ 0,5."],
        ["Each user gets a label −, neutral or + from their leaning (rescaled to 0–1: ≤ 0.3 is −, ≥ 0.7 is +).",
         "Communities are found with Eva, a Louvain-style algorithm balancing modularity and label purity. When the cdlib package is missing, Louvain is used instead and this is stated.",
         "A community is a chamber when its majority label is − or +, purity > 0.7 and conductance ≤ 0.5."]),
       [("buồng ⇔ độ_thuần(C) > 0,7 và φ(C) ≤ 0,5", "", "Chamber ⇔ purity(C) > 0.7 and φ(C) ≤ 0.5.")],
       ["morini2021", "citraro2020"]),
    _a("pp_cin", "so_sanh", ("CIN — Cinelli et al. (2021)", "CIN — Cinelli et al. (2021)"),
       ("Trang So sánh phương pháp.", "Method comparison page."),
       (["Với mỗi người tính độ nghiêng của bản thân xᵢ và độ nghiêng trung bình của các nguồn tin của họ xᵢᴺ.",
         "Người ở “vùng buồng” khi cả hai cùng dấu và cùng vượt ngưỡng τ. Bài gốc đọc buồng từ bản đồ mật độ (x, xᴺ) chứ không có ngưỡng; τ = 0,5 là phỏng theo.",
         "Cộng đồng (Louvain) là buồng khi từ 50% thành viên đủ dữ liệu ở vùng buồng và độ nghiêng trung bình của cộng đồng vượt τ."],
        ["For each user, their own leaning xᵢ and the mean leaning of their news sources xᵢᴺ are computed.",
         "A user is in the “chamber zone” when both have the same sign and both exceed the threshold τ. The original paper reads chambers off a density map of (x, xᴺ) without a threshold; τ = 0.5 is an adaptation.",
         "A (Louvain) community is a chamber when at least 50% of members with enough data are in the chamber zone and the community's mean leaning exceeds τ."]),
       [("xᵢᴺ = (1 / |N→(i)|) · Σ_{j ∈ N→(i)} xⱼ", "N→(i): các nguồn tin của i (hàng xóm ra).", "N→(i): the news sources of i (out-neighbours)."),
        ("vùng_buồng(i) ⇔ |xᵢ| ≥ τ ,  |xᵢᴺ| ≥ τ ,  xᵢ · xᵢᴺ > 0", "", "")],
       ["cinelli2021", "cinelli2020"]),
    _a("pp_rwc", "so_sanh", ("RWC — Garimella et al. (2018)", "RWC — Garimella et al. (2018)"),
       ("Trang So sánh phương pháp.", "Method comparison page."),
       (["Mỗi thành phần liên thông từ 10 người được chia đôi bằng METIS; thiếu gói thì dùng Kernighan–Lin, đồ thị lớn dùng vectơ Fiedler.",
         "Độ tranh cãi qua bước ngẫu nhiên (RWC): thả 300 bước ngẫu nhiên từ mỗi phía, mỗi bước tối đa 60 nhịp, dừng khi chạm một người thuộc 10% bậc cao nhất của một trong hai phía. "
         "Đếm xem bước xuất phát ở phía nào thì dừng ở phía nào.",
         "Mỗi phía là buồng khi RWC ≥ 0,5 và độ thuần (theo dấu) của phía ≥ 0,7."],
        ["Each connected component of at least 10 users is bisected with METIS; without the package Kernighan–Lin is used, and the Fiedler vector on large graphs.",
         "Random Walk Controversy: 300 random walks start from each side, at most 60 steps each, stopping on a user among the top 10% by degree of either side. "
         "It counts on which side walks from each side end.",
         "Each side is a chamber when RWC ≥ 0.5 and its (sign) purity is ≥ 0.7."]),
       [("RWC = P_XX · P_YY − P_XY · P_YX", "P_AB: xác suất bước xuất phát ở phía A dừng ở phía B.", "P_AB: probability that a walk starting on side A ends on side B.")],
       ["garimella2018", "villa2021", "karypis1998", "kernighan1970"]),
    _a("pp_inf", "so_sanh", ("INF — Cossard et al. (2020)", "INF — Cossard et al. (2020)"),
       ("Trang So sánh phương pháp (cần gói infomap).", "Method comparison page (needs the infomap package)."),
       (["Chia cộng đồng bằng Infomap trên mạng có hướng theo chiều luồng tin: tìm cách chia cho phép mô tả ngắn nhất đường đi của một người đi ngẫu nhiên trên mạng.",
         "Cộng đồng từ 3 người là buồng khi độ nghiêng trung bình có trị tuyệt đối ≥ 0,5 và RWC giữa cộng đồng với phần còn lại ≥ 0,5."],
        ["Communities are found with Infomap on the directed network in the direction of information: the split that gives the shortest description of a random walker's path.",
         "A community of at least 3 users is a chamber when the absolute mean leaning is ≥ 0.5 and the RWC between the community and the rest is ≥ 0.5."]),
       [("buồng ⇔ |x̄(C)| ≥ 0,5 và RWC(C, V∖C) ≥ 0,5", "", "Chamber ⇔ |x̄(C)| ≥ 0.5 and RWC(C, V∖C) ≥ 0.5.")],
       ["cossard2020", "rosvall2008", "garimella2018"]),
    _a("bo_do", "so_sanh", ("Đo độ chính xác trên kịch bản có đáp án", "Measuring accuracy on scenarios with known answers"),
       ("Trang So sánh phương pháp (thẻ “Hiệu quả”); thẻ “Kiểm chứng & giới hạn” ở trang này.",
        "Method comparison page (“Effectiveness” tab); the “Validation & limitations” tab on this page."),
       (["Tám kịch bản tổng hợp S1–S8 cấy sẵn buồng (và các “bẫy” trông giống buồng) nên biết trước ai là lõi. Mỗi kịch bản chạy với nhiều hạt giống.",
         "Mỗi phương pháp được chấm độ chính xác, độ phủ, F1 ở mức từng người so với lõi thật, và số người báo nhầm ở kịch bản bẫy.",
         "Hiệu chỉnh công bằng: ngưỡng của mỗi phương pháp được chọn trên một bộ hạt giống riêng rồi chấm trên bộ hạt giống khác. "
         "Phần chia cộng đồng chỉ dựng một lần, đổi ngưỡng chỉ áp lại ngưỡng.",
         "Độ trùng giữa buồng của hai phương pháp đo bằng Jaccard."],
        ["Eight synthetic scenarios S1–S8 have planted chambers (and chamber-like “traps”), so the cores are known. Each scenario is run with several seeds.",
         "Each method is scored on per-user Precision, Recall and F1 against the true cores, and on the number of false alarms in trap scenarios.",
         "Fair calibration: each method's thresholds are chosen on a separate set of seeds and scored on different seeds. "
         "Communities are built once; changing thresholds only re-applies them.",
         "Overlap between two methods' chambers is measured with Jaccard."]),
       [("P = TP / (TP + FP) ,  R = TP / (TP + FN) ,  F1 = 2·P·R / (P + R)", "TP: lõi thật được tìm ra; FP: báo nhầm; FN: bỏ sót.",
         "TP: true cores found; FP: false alarms; FN: missed cores."),
        ("J(A, B) = |A ∩ B| / |A ∪ B|", "", "")]),
    _a("kiem_chung", "so_sanh", ("Kiểm chứng thống kê: mô hình ngẫu nhiên đối chứng, độ ổn định, kiểm định", "Statistical validation: null models, stability, tests"),
       ("Thẻ “Kiểm chứng & giới hạn” ở trang này (kết quả do bộ kiểm chứng chạy ngoài EchoScope ghi lại).",
        "The “Validation & limitations” tab on this page (results recorded by the validation suite run outside EchoScope)."),
       (["Mô hình ngẫu nhiên đối chứng: hoán đổi đích của hai cạnh (u₁ → v₁, u₂ → v₂) thành (u₁ → v₂, u₂ → v₁), giữ nguyên bậc vào/ra của mọi người; lặp 10 lần số cạnh. "
         "Bản “giữ cộng đồng” chỉ hoán đổi trong cùng khối cộng đồng. So số buồng, Betti₁ thật với phân bố trên đồ thị null để ra giá trị p thực nghiệm.",
         "Độ ổn định: chạy lại với nhiều hạt giống Louvain, đo ARI giữa các cách chia, Jaccard của tập lõi và tương quan hạng Spearman của điểm cá nhân.",
         "So hai nhóm bằng kiểm định Mann–Whitney và cỡ hiệu ứng Cliff's δ; nhiều phép so thì hiệu chỉnh Benjamini–Hochberg; khoảng tin cậy 95% bằng lấy mẫu lặp có hoàn lại."],
        ["Null model: the targets of two edges (u₁ → v₁, u₂ → v₂) are swapped to (u₁ → v₂, u₂ → v₁), keeping everyone's in/out-degree; repeated 10 times the number of edges. "
         "The “community-preserving” version only swaps inside the same community block. The real number of chambers and Betti₁ are compared with the null distribution to get an empirical p-value.",
         "Stability: re-run with several Louvain seeds and measure ARI between partitions, Jaccard of core sets and Spearman rank correlation of individual scores.",
         "Two groups are compared with the Mann–Whitney test and Cliff's δ effect size; multiple comparisons use the Benjamini–Hochberg correction; 95% confidence intervals use the bootstrap."]),
       [("p = ( 1 + #{đối chứng ≥ thật} ) / ( 1 + số đồ thị đối chứng )", "Giá trị p thực nghiệm.", "Empirical p-value (null ≥ observed)."),
        ("ARI = ( RI − E[RI] ) / ( max RI − E[RI] )", "RI: tỉ lệ cặp người được hai cách chia xếp giống nhau.", "RI: share of user pairs treated the same by both partitions."),
        ("δ = ( #{x > y} − #{x < y} ) / ( n_x · n_y )", "Cliff's δ.", "Cliff's δ.")],
       ["fosdick2018", "hubert1985", "mann1947", "cliff1993", "benjamini1995", "efron1979"]),
    _a("chu_de", "ngon_ngu", ("Phân loại chủ đề", "Topic classification"),
       ("Trang Nạp dữ liệu (phân tích chủ đề), bước 1 của quy trình phân tích (gắn chủ đề theo sự kiện), trang Thử mô hình.",
        "Load data page (AI topic analysis), pipeline step 1 (topics per event), Try models page."),
       (["Chín chủ đề cố định và “Khác”. Mô hình đang dùng do đánh giá chuẩn ở trang Thử mô hình chọn theo F1 trung bình các lớp trên 20% dữ liệu có nhãn giữ lại (chia phân tầng).",
         "Mặc định: ghép TF-IDF theo từ (1–2 từ) và theo ký tự (2–5 ký tự), rồi SVM tuyến tính (C = 0,3, cân bằng lớp để các chủ đề ít mẫu không bị lấn át). Các ứng viên khác: hồi quy logistic, Bayes ngây thơ bù.",
         "Ứng viên không cần mẫu NLI (facebook/bart-large-mnli cho tiếng Anh, mDeBERTa-v3 đa ngôn ngữ): hỏi mô hình “văn bản có ủng hộ câu ‘Đây là một bài viết về X’ không” cho từng chủ đề.",
         "Trong quy trình phân tích, chủ đề gán theo sự kiện bằng bỏ phiếu đa số trên vài nội dung mẫu; dưới ngưỡng tin cậy 0,30 thì để trống. Bộ dữ liệu có sẵn cột chủ đề thì dùng nguyên.",
         "Mô hình học từ xác nhận của người dùng (TF-IDF ký tự + SVM tuyến tính có hiệu chỉnh xác suất) chỉ được dùng khi có từ 200 mẫu và không kém mô hình mặc định trên cùng tập giữ lại."],
        ["Nine fixed topics plus “Other”. The model in use is picked by the benchmark on the Try models page, by macro-F1 on a held-out 20% of labelled data (stratified split).",
         "Default: word TF-IDF (1–2 words) joined with character TF-IDF (2–5 characters), then a Linear SVM (C = 0.3, class-balanced so topics with few samples are not drowned out). Other candidates: logistic regression, Complement Naive Bayes.",
         "Zero-shot NLI candidates (facebook/bart-large-mnli for English, multilingual mDeBERTa-v3): the model is asked “does the text support ‘This is a post about X’” for each topic.",
         "In the pipeline, topics are assigned per event by majority vote over a few sample texts; below a confidence of 0.30 the topic is left empty. A dataset's own topic column is used as is.",
         "A model learned from user confirmations (character TF-IDF + probability-calibrated Linear SVM) is only used with at least 200 samples and when it is not worse than the default on the same held-out set."]),
       [("tfidf(t, d) = (1 + ln tf(t, d)) · ( ln( (1 + N) / (1 + df(t)) ) + 1 )", "tf: số lần t xuất hiện trong văn bản d; df: số văn bản chứa t; N: số văn bản. Vectơ được chuẩn hoá độ dài 1.",
         "tf: occurrences of t in document d; df: documents containing t; N: number of documents. Vectors are normalised to length 1."),
        ("SVM tuyến tính: min ½‖w‖² + C · Σ max(0, 1 − yᵢ · w·xᵢ)²", "Một bộ phân loại cho mỗi chủ đề (một-chọi-phần-còn-lại).", "Linear SVM, one classifier per topic (one-vs-rest)."),
        ("macro-F1 = (1 / K) · Σₖ F1ₖ", "K: số chủ đề.", "K: number of topics."),
        ("không cần mẫu: chủ_đề = argmax_X P( kéo_theo | văn bản, “Đây là một bài viết về X.” )", "", "Zero-shot: topic = argmax over X of P(entailment | text, “This is a post about X.”).")],
       ["salton1988", "cortes1995", "fan2008", "sklearn", "yin2019", "lewis2020", "he2021", "hf_bart_mnli", "hf_mdeberta"]),
    _a("tin_gia", "ngon_ngu", ("Phân loại tin thật / tin giả từ văn bản", "Real / fake classification from text"),
       ("Trang Nạp dữ liệu (kiểm tra thật/giả), trang Thử mô hình, mục kiểm chứng trên bộ dữ liệu tham khảo ở trang này.",
        "Load data page (real/fake check), Try models page, the reference-dataset check on this page."),
       (["Ngôn ngữ được nhận theo từng dòng: trên 2% chữ cái có dấu tiếng Việt thì là tiếng Việt, ngược lại là tiếng Anh.",
         "Tiếng Anh: RoBERTa đã tinh chỉnh sẵn (hamzab/roberta-fake-news-classification). Tiếng Việt: PhoBERT đã tinh chỉnh sẵn "
         "(Vietchemistryyy/fake-news-phobert-vietnamese). Cả hai chỉ dùng để suy luận, EchoScope không huấn luyện lại.",
         "Mô hình phụ trợ: ghép TF-IDF theo ký tự (2–5) và theo từ (1–2), hồi quy logistic (C = 10); học lại từ đầu mỗi khi có thêm 20 nhãn thật. "
         "Ngoài nhãn của bộ dữ liệu bạn nạp, kho mẫu còn lấy nhãn gốc của các bộ tham khảo có trên máy: FakeNewsNet, COVID-19 CONSTRAINT, ViFN, ReINTEL, VFND "
         "(không lấy ViFactCheck vì câu sai ở chi tiết số liệu nên kiểu mô hình này không phân biệt được, và không lấy các bộ giật tít vì chỉ có nhãn “thật”).",
         "Kết quả đo 12/2026 trên 20% mẫu giữ lại của mỗi bộ (8.967 mẫu): mô hình phụ trợ đúng 87,4% (bản cân bằng lớp 86,7%, cách học ban đầu 84,1% trên cùng dữ liệu); "
         "riêng các bộ tiếng Việt macro-F1 khoảng 0,87.",
         "Kết hợp xếp chồng: một hồi quy logistic nhỏ học cách trộn xác suất “giả” của Transformer và của mô hình phụ trợ, "
         "dùng xác suất dự đoán chéo (5 phần), trên tối đa 3.000 mẫu của kho vì PhoBERT/RoBERTa chạy chậm trên CPU. Chỉ bật khi có từ 200 nhãn thật và độ chính xác kết hợp cao hơn cả hai mô hình thành phần.",
         "Độ chính xác thật của hai mô hình Transformer được đo lại ở mục kiểm chứng trên bộ dữ liệu tham khảo: FakeNewsNet (tiêu đề tiếng Anh), "
         "VFND (tiếng Việt) và COVID-19 CONSTRAINT."],
        ["Language is detected per row: more than 2% of letters carrying Vietnamese diacritics means Vietnamese, otherwise English.",
         "English: a fine-tuned RoBERTa (hamzab/roberta-fake-news-classification). Vietnamese: a fine-tuned PhoBERT "
         "(Vietchemistryyy/fake-news-phobert-vietnamese). Both are used for inference only; EchoScope does not retrain them.",
         "Auxiliary model: character (2–5) and word (1–2) TF-IDF combined, logistic regression (C = 10); retrained from scratch every 20 new true labels. "
         "Besides the labels of the datasets you load, the sample store also takes the original labels of the reference datasets on this machine: FakeNewsNet, COVID-19 CONSTRAINT, ViFN, ReINTEL, VFND "
         "(not ViFactCheck, whose false claims differ only in details this kind of model cannot tell apart, nor the clickbait sets, which only have “real” labels).",
         "Measured in 12/2026 on 20% held out from each dataset (8,967 samples): the auxiliary model is 87.4% accurate (the class-balanced version 86.7%, the original recipe 84.1% on the same data); "
         "macro-F1 about 0.87 on the Vietnamese datasets.",
         "Stacking: a small logistic regression learns how to blend the “fake” probability of the Transformer and of the auxiliary model, "
         "using out-of-fold probabilities (5 folds), on at most 3,000 samples of the store because PhoBERT/RoBERTa are slow on CPU. It is only switched on with at least 200 true labels and when the blend beats both component models.",
         "The true accuracy of the two Transformer models is re-measured in the reference-dataset check: FakeNewsNet (English headlines), "
         "VFND (Vietnamese) and COVID-19 CONSTRAINT."]),
       [("P(fake | x) = σ(w·x + b) ,  σ(z) = 1 / (1 + e^(−z))", "Hồi quy logistic.", "Logistic regression."),
        ("P_kết_hợp = σ( a · P_transformer + b · P_tfidf + c )", "a, b, c học từ nhãn thật.", "Stacked probability; a, b, c are learned from true labels.")],
       ["liu2019", "nguyen2020", "hf_roberta_fake", "hf_phobert_fake", "wolpert1992", "sklearn", "shu2020", "patwa2021", "vfnd", "vifn2025", "reintel2020"]),
    _a("hoc_dan", "ngon_ngu", ("Cơ chế học dần của các mô hình", "How models learn over time"),
       ("Chạy ngầm mỗi khi có thêm nhãn thật; không có thẻ riêng trên giao diện.", "Runs in the background whenever new true labels arrive; it has no tab of its own in the interface."),
       (["Mỗi mô hình có một kho mẫu chỉ nhận nhãn thật (nhãn gốc của bộ dữ liệu hoặc người dùng sửa/xác nhận), không bao giờ nhận dự đoán của chính mô hình.",
         "Khi kho có thêm đủ mẫu mới, mô hình được huấn luyện lại từ đầu trên toàn kho. Mô hình chủ đề giữ lại nguyên vài bộ dữ liệu (GroupShuffleSplit, 20%); "
         "mô hình tin giả giữ lại 20% mẫu của mỗi bộ, cố định theo mã băm văn bản nên tập kiểm tra không đổi giữa các lần học.",
         "Với mô hình tin giả, điểm của bản cũ được tính bằng cách học lại đúng công thức cũ trên tập học hiện tại, vì bản đang dùng đã học cả tập kiểm tra nên chấm trực tiếp sẽ bị thổi phồng.",
         "Bản mới chỉ thay bản cũ khi điểm mới ≥ điểm cũ − 0,01 trên cùng tập giữ lại; nếu không thì ghi “bị từ chối”. Giữ 5 phiên bản gần nhất để quay về."],
        ["Each model has a sample store that only takes true labels (a dataset's own labels or user corrections/confirmations), never the AI's own predictions.",
         "When enough new samples arrive, the model is retrained from scratch on the whole store. The topic model holds out whole datasets (GroupShuffleSplit, 20%); "
         "the fake-news model holds out 20% of each dataset, fixed by a hash of the text so the test set stays the same between retrains.",
         "For the fake-news model, the old version is scored by retraining its recipe on the current training split, because the model in use has already seen the test set and scoring it directly would be inflated.",
         "A new version only replaces the old one when new score ≥ old score − 0.01 on the same held-out set; otherwise it is recorded as “rejected”. The last 5 versions are kept for rollback."]),
       [("nhận bản mới ⇔ điểm_mới ≥ điểm_cũ − 0,01", "", "Accept the new version ⇔ new_score ≥ old_score − 0.01.")],
       ["sklearn"]),
    _a("goi_y_chu_de", "ngon_ngu", ("Gợi ý “chủ đề nên chọn”", "Suggesting which topics to keep"),
       ("Cột “Máy gợi ý” trong bảng chủ đề ở trang Nạp dữ liệu.", "The “AI suggestion” column of the topic table on the Load data page."),
       (["Mỗi lần bạn lọc bộ dữ liệu theo chủ đề, EchoScope ghi lại chủ đề nào được chọn và không được chọn.",
         "Khi có từ 6 dòng lịch sử với cả hai loại, một hồi quy logistic được huấn luyện lại từ đầu trên các đặc trưng: tỉ lệ đúng, tỉ lệ sai, "
         "độ dễ xác định, lôgarit số dòng, tên chủ đề và ngôn ngữ chính.",
         "Con số hiển thị là xác suất “sẽ được chọn” × 100. Nó phản ánh thói quen chọn của bạn, không phải mức nguy hiểm của chủ đề."],
        ["Each time you filter a dataset by topic, EchoScope records which topics were kept and which were not.",
         "With at least 6 history rows of both kinds, a logistic regression is retrained from scratch on the features: share correct, share wrong, "
         "ease of identification, log of row count, topic name and main language.",
         "The number shown is the probability of “will be kept” × 100. It reflects your selection habits, not how dangerous a topic is."]),
       [("gợi_ý = 100 · σ(w·x + b)", "", "Suggestion = 100 · σ(w·x + b).")],
       ["sklearn"]),
    _a("dich_may", "ngon_ngu", ("Dịch máy Anh ⇄ Việt", "English ⇄ Vietnamese machine translation"),
       ("Bản dịch dưới các bài mẫu ở trang Nạp dữ liệu, Thử mô hình và mục kiểm chứng bộ dữ liệu tham khảo.",
        "Translations under sample posts on the Load data and Try models pages and in the reference-dataset check."),
       (["Gọi mô hình ngôn ngữ lớn Gemini của Google qua mạng; EchoScope không chạy mô hình dịch trên máy. Cần Internet và khoá truy cập (nhập ở thẻ Cài đặt của trang này, hoặc đặt biến môi trường GEMINI_API_KEY).",
         "Các câu được gom nhóm và gửi song song; mô hình hết hạn mức hoặc quá tải thì chuyển sang mô hình kế tiếp trong danh sách.",
         "Câu đã dịch được lưu vào bộ nhớ đệm trên đĩa để không dịch lại. Khi Gemini lỗi, EchoScope báo lỗi chứ không trả bản dịch khác."],
        ["Google's Gemini large language model is called through its API; EchoScope runs no local translation model. It needs Internet access and an API key (entered in the Settings tab of this page, or set via the GEMINI_API_KEY environment variable).",
         "Sentences are batched and sent in parallel; when a model is out of quota or overloaded, the next model in the list is tried.",
         "Translated sentences are cached on disk so they are not translated again. When Gemini fails, EchoScope reports the error instead of returning another translation."]),
       [], ["gemini"]),
    _a("thuat_ngu", "ngon_ngu", ("Đề xuất thuật ngữ và phân cụm chủ đề tham khảo", "Term suggestion and reference topic clustering"),
       ("Nút “Tìm đề xuất từ bộ dữ liệu hiện tại” trong mục Thuật ngữ; bảng “Chủ đề (tự phân cụm)” của mục kiểm chứng bộ dữ liệu tham khảo.",
        "The “Find suggestions in the current dataset” button in the Glossary; the “Topic (auto-clustered)” table of the reference-dataset check."),
       (["Đề xuất thuật ngữ: đếm các cụm 1–3 từ trong văn bản của bộ dữ liệu, giữ cụm xuất hiện từ 5 lần và chưa có trong từ điển, xếp theo tổng TF-IDF. "
         "Chỉ đề xuất; bạn duyệt mới thêm. Nút “Tra nghĩa” lấy đoạn tóm tắt từ Wikipedia.",
         "Phân cụm chủ đề tham khảo: biến mỗi tiêu đề thành vectơ TF-IDF rồi chia K cụm bằng K-Means; tên cụm là 3 từ có trọng số cao nhất ở tâm cụm."],
        ["Term suggestion: 1–3-word phrases in the dataset's text are counted; phrases occurring at least 5 times and not yet in the glossary are kept and ranked by total TF-IDF. "
         "They are only suggestions; nothing is added until you approve. “Look up” fetches a summary from Wikipedia.",
         "Reference topic clustering: each headline becomes a TF-IDF vector and K-Means splits them into K clusters; a cluster's name is the 3 highest-weighted words at its centre."]),
       [("K-Means: min Σₖ Σ_{x ∈ Cₖ} ‖x − μₖ‖²", "μₖ: tâm cụm k.", "μₖ: centre of cluster k.")],
       ["salton1988", "lloyd1982", "sklearn"]),
    _a("mo_phong", "dataset", ("Mô phỏng từ bộ dữ liệu đã nạp và thang vá", "Simulating from loaded datasets and the patch ladder"),
       ("Trang Mô phỏng dữ liệu, thẻ “Từ bộ dữ liệu đã nạp”.", "Data simulation page, “From loaded datasets” tab."),
       (["Mỗi nguồn được lấy mẫu kiểu lăn cầu tuyết: bắt đầu từ các người bậc cao nhất, lan sang hàng xóm cho tới đủ hạn mức, giữ mọi dòng có cả hai đầu được chọn. "
         "Mã người dùng gắn tiền tố nguồn để không trùng.",
         "Chạy phân tích để chẩn đoán. Nếu chưa đủ số buồng mong muốn thì vá theo bậc, mỗi bậc chỉ thêm dòng và đánh dấu nguồn gốc: "
         "B1 mượn thêm dữ liệu thật phù hợp; B2 khép vòng (thêm cạnh đóng một đường sẵn có khi hai người đã cùng một sự kiện thật và vòng mới không bị lấp); "
         "B3 tăng gắn kết nội bộ; B4 đồng nhất nội dung; B5 cấy buồng tổng hợp.",
         "Tổng số dòng vá bị chặn theo tỉ lệ tối đa (mặc định 20% bộ dữ liệu). Sau mỗi bậc chạy lại toàn bộ quy trình phân tích vì ngưỡng phân vị thay đổi.",
         "Mục tiêu số buồng có thể chọn “Ngẫu nhiên”: khi đó không đặt mục tiêu và không vá, bộ dữ liệu giữ nguyên như dữ liệu đã chọn nên có 0, 1 hay nhiều buồng là do dữ liệu quyết định.",
         "Kiểm chứng cuối: nạp lại tệp từ đĩa, chạy phân tích của EchoScope, lập minh chứng cho từng buồng và phản chứng “bỏ vá” để phân loại buồng tự nhiên / nhờ vá / tổng hợp."],
        ["Each source is snowball-sampled: start from the highest-degree users, spread to neighbours up to the budget, and keep every row with both ends selected. "
         "User IDs get a source prefix to avoid clashes.",
         "The pipeline is run to diagnose. If the desired number of chambers is not reached, patching proceeds tier by tier, only adding rows and marking their origin: "
         "B1 borrows more suitable real data; B2 closes loops (adds an edge closing an existing path when the two users already share a real event and the new loop is unfilled); "
         "B3 tightens the group; B4 makes content homogeneous; B5 plants a synthetic chamber.",
         "The total number of patched rows is capped by a maximum share (20% of the dataset by default). After each tier the whole pipeline is re-run because percentile thresholds change.",
         "The target number of chambers can be set to “Random”: then there is no target and no patching, the dataset stays as selected, so whether it has 0, 1 or many chambers is up to the data.",
         "Final check: the file is reloaded from disk, EchoScope's pipeline is run, evidence is built for each chamber, and an “unpatched” counter-check classifies chambers as natural / patched / synthetic."]),
       [("tỉ_lệ_vá = số dòng vá / số dòng bộ dữ liệu ≤ 0,20", "", "Patch share = patched rows / dataset rows ≤ 0.20.")],
       ["goodman1961"]),
    _a("mo_phong_mxh", "dataset", ("Mô phỏng mạng xã hội", "Social network simulation"),
       ("Trang Mô phỏng dữ liệu, thẻ “Mô phỏng mạng xã hội” (mục “Các bài viết đã thêm” và “Mô phỏng”).",
        "Data simulation page, “Social network simulation” tab (“Added posts” and “Simulation” sections)."),
       (["Kho nội dung: các bài thật đã kiểm chứng trong mục “Các bài viết đã thêm”, biến thể tổng hợp sinh từ chúng (đăng lại, giật tít, cắt ghép, hỏi thực hư, đính chính), "
         "tin rác (ảnh chế, rao vặt, tử vi…) và bài từ các bộ dữ liệu tin giả tiếng Việt đã công bố (ViFN, VFND, ReINTEL, ViFactCheck, tiêu đề giật tít). "
         "Mỗi bài có hướng: cổ xuý câu chuyện, bác bỏ, hoặc trung tính.",
         "Người dùng ẩn danh (mặc định 20.000, tối đa 50.000) chia vào các cộng đồng tiềm ẩn; mỗi người có vai trò (người thường, người im lặng, người có ảnh hưởng, trang tin, tài khoản tự động, "
         "người kiểm chứng, người hay cãi), mức hoạt động, sở thích và quan điểm theo từng chủ đề. Một số cộng đồng là “buồng thiết kế”: quan điểm cực, theo dõi khép kín.",
         "Mạng theo dõi có hướng dựng theo đồng loại, sở thích và gắn kết ưu tiên. Mỗi bài lan theo bảng tin (người mình theo dõi + gợi ý theo sở thích); "
         "người thấy bài chọn bỏ qua, thả cảm xúc, bình luận, chia sẻ hoặc chia sẻ kèm bác bỏ; chia sẻ mở làn lan mới, bình luận sinh luồng trả lời.",
         "Sau mỗi giai đoạn mạng tự thay đổi: bỏ theo dõi người bất đồng, theo dõi người đồng quan điểm, quan điểm dịch dần theo người mình theo dõi (tin có giới hạn), "
         "phân cực nhóm và hiệu ứng phản tác dụng; người mới tham gia qua lời mời, người ít hoạt động rời mạng. Nhờ vậy cộng đồng thường “dễ phân cực” có thể tự thành buồng.",
         "Đáp án buồng đo trên mạng cuối cùng: một cộng đồng là buồng khi tỉ lệ theo dõi nội bộ ≥ 0,75, độ lệch quan điểm về chủ đề lõi ≤ 0,25 và |quan điểm trung bình| ≥ 0,45. "
         "Kết quả được xuất thành bảng cạnh cùng định dạng với dữ liệu thật để chạy phát hiện buồng và so với đáp án.",
         "Số buồng thiết kế có thể chọn “Ngẫu nhiên”: mô phỏng tự bốc theo hạt giống 0 buồng (25%), 1 buồng (25%) hoặc từ 2 tới khoảng 12% số cộng đồng (50%), "
         "và bốc ngẫu nhiên cả tỉ lệ cộng đồng dễ phân cực, nên số buồng thật chỉ biết sau khi chạy.",
         "“Xem trước mô phỏng” chỉ chạy mô phỏng (vài giây) và hiện báo cáo; “Tạo bộ dữ liệu” chạy thêm phát hiện buồng và nạp kết quả vào phiên."],
        ["Content pool: the fact-checked real posts in “Added posts”, synthetic variants generated from them (reposts, clickbait, doctored versions, “is this true?” posts, corrections), "
         "noise posts (memes, ads, horoscopes…) and posts from published Vietnamese fake-news datasets (ViFN, VFND, ReINTEL, ViFactCheck, clickbait headlines). "
         "Each post has a direction: promoting the story, refuting it, or neutral.",
         "Anonymous users (20,000 by default, up to 50,000) are split into latent communities; each has a role (regular, lurker, influencer, news page, bot, "
         "fact-checker, contrarian), an activity level, and interests and stances per topic. Some communities are “designed chambers”: extreme stances, closed following.",
         "A directed follow network is built from homophily, interests and preferential attachment. Each post spreads through feeds (followed accounts + interest-based suggestions); "
         "a user who sees it ignores, reacts, comments, shares or shares with a rebuttal; shares start new waves, comments start reply threads.",
         "After each phase the network changes: users unfollow people who disagree, follow like-minded ones, and shift their stance towards those they follow (bounded confidence), "
         "with group polarisation and a backfire effect; newcomers join via invitations and inactive users leave. So an ordinary “polarisable” community can become a chamber on its own.",
         "Ground-truth chambers are measured on the final network: a community is a chamber when its internal follow share ≥ 0.75, the stance spread on its core topic ≤ 0.25 and |mean stance| ≥ 0.45. "
         "The result is exported as an edge table in the same format as real data so chamber detection can be run and compared with the ground truth.",
         "The number of designed chambers can be “Random”: the simulation draws from the seed 0 chambers (25%), 1 chamber (25%) or 2 up to about 12% of the communities (50%), "
         "and also draws the share of polarisable communities, so the real number is only known after the run.",
         "“Preview simulation” only runs the simulation (a few seconds) and shows the report; “Build dataset” also runs chamber detection and loads the result into the session."]),
       [("buồng ⇔ nội_bộ ≥ 0,75  ∧  σ(quan điểm) ≤ 0,25  ∧  |μ(quan điểm)| ≥ 0,45", "Đáp án buồng của một cộng đồng trên mạng cuối cùng.",
         "Ground-truth chamber: internal follow share, stance spread and mean stance of a community on the final network."),
        ("x ← x + μ · ( x̄_theo_dõi − x )   khi |x̄_theo_dõi − x| nhỏ", "Quan điểm dịch về trung bình người mình theo dõi (tin có giới hạn).",
         "Stance moves towards the mean of followed accounts when they are close enough (bounded confidence).")],
       ["hegselmann2002", "vifn2025", "vfnd", "reintel2020", "vifactcheck2025"]),
    _a("rut_gon", "dataset", ("Rút gọn bộ dữ liệu lớn", "Reducing a large dataset"),
       ("Trang Nạp dữ liệu, khi bộ dữ liệu quá lớn so với RAM của máy.", "Load data page, when the dataset is too large for the machine's RAM."),
       (["Không cắt dòng ngẫu nhiên vì sẽ làm đứt các vòng thông tin (Betti₁ giảm, buồng thật có thể biến mất). Ba cách cắt đều giữ một mảnh dữ liệu liền mạch.",
         "Theo thời gian: giữ các dòng mới nhất (bị khoá khi cột thời gian chỉ là số thứ tự). Theo sự kiện: giữ trọn các sự kiện lớn nhất cho tới đủ số dòng. "
         "Lăn cầu tuyết: lan từ người hoạt động nhiều nhất sang hàng xóm, giữ mọi dòng có cả hai đầu trong tập đã chọn.",
         "Trước khi chạy phân tích, EchoScope ước tính RAM cần theo số dòng và so với RAM còn trống; không đủ thì từ chối và gợi ý rút gọn."],
        ["Rows are never dropped at random because that breaks information loops (Betti₁ falls and real chambers may vanish). All three methods keep one contiguous piece of data.",
         "By time: keep the most recent rows (disabled when the time column is only a sequence number). By event: keep the largest events whole until the row budget is reached. "
         "Snowball: spread from the most active user to neighbours and keep every row with both ends in the selected set.",
         "Before running the pipeline, EchoScope estimates the RAM needed from the row count and compares it with free RAM; if it is not enough it refuses and suggests reducing."]),
       [("RAM_ước_tính ≈ 3,4 GB cho mỗi 1 triệu dòng", "Số đo thực nghiệm, tỉ lệ thuận với số dòng.", "Empirical estimate: about 3.4 GB per 1 million rows, linear in the row count.")],
       ["goodman1961"]),
]


def glossary_payload(glossary: list[dict], user_terms: list[dict]) -> list[dict]:
    """Danh sách thuật ngữ hợp nhất cho /api/glossary: hệ thống + chuyên ngành + người dùng thêm."""
    out = [dict(t, goc="he_thong") for t in APP_TERMS]
    for t in glossary:
        nhom, en_gt = GLOSSARY_EN.get(t["en"], ("ai", None))
        out.append({"nhom": nhom, "vi": t["vi"], "en": t["en"], "giai_thich": t["giai_thich"], "giai_thich_en": en_gt,
                    "danh_dau": bool(t.get("kho_hieu", True)), "goc": "chuyen_nganh"})
    for t in user_terms:
        out.append({"nhom": "nguoi_dung", "vi": t.get("vi"), "en": t.get("en"), "giai_thich": t.get("giai_thich"),
                    "giai_thich_en": None, "danh_dau": True, "goc": "nguoi_dung", "nguon": t.get("nguon")})
    return out


def docs_payload() -> dict:
    """Thuật toán + tài liệu tham khảo cho /api/ai_docs; tài liệu được đánh số theo thứ tự trích dẫn đầu tiên."""
    order: list[str] = []
    for a in ALGORITHMS:
        for k in a["nguon"]:
            if k not in order:
                order.append(k)
    refs = [{"so": i + 1, "ma": k, **REFERENCES[k]} for i, k in enumerate(order)]
    so = {r["ma"]: r["so"] for r in refs}
    algos = [dict(a, nguon=[so[k] for k in a["nguon"]]) for a in ALGORITHMS]
    return {"nhom": NHOM_THUAT_TOAN, "thuat_toan": algos, "tai_lieu": refs}
