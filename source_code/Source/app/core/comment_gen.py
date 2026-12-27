"""
comment_gen.py
==============
Sinh nội dung bình luận / caption chia sẻ cho người dùng ẩn danh trong mô phỏng "Từ bài viết thật".

Không dùng bình luận thật của ai: các mẫu câu do nhóm phát triển tự viết, mô phỏng văn phong
thường gặp trên Facebook Việt Nam (viết tắt, emoji, gọi bạn bè, hỏi nguồn, khẳng định tin giả…).
Mỗi người dùng có một "giọng" cố định (persona) để bình luận của cùng một người nhất quán.
"""

from __future__ import annotations

import random
import re

STYLES = ("teen", "thuong", "nghiem", "hai")
STYLE_WEIGHTS = (0.3, 0.4, 0.15, 0.15)
STYLE_VI = {"teen": "viết tắt, teencode", "thuong": "thông thường", "nghiem": "nghiêm túc", "hai": "hay đùa"}

KINDS = {
    "ai_image": ("ảnh ai", "ai dựng", "do ai", "ảnh ", "video", "clip"),
    "child": ("bắt cóc", "trẻ em", "học sinh", "bé ", "dụ dỗ"),
    "accident": ("tai nạn", "xe khách", "lao xuống", "chết", "hy sinh", "tử vong"),
    "scam": ("lừa đảo", "cuộc gọi", "thu tiền", "thi hộ", "mất tiền", "mạo danh", "giả danh", "deepfake",
             "đường link", "mã otp", "quà tri ân", "trúng thưởng", "việc nhẹ lương cao", "chiếm đoạt",
             "tài khoản ngân hàng", "sinh trắc học", "rút tiền", "giả mạo"),
    "disaster": ("lũ", "đê", "đập", "bão", "mưa", "sạt lở", "từ thiện", "cứu trợ", "ủng hộ", "ngập", "thiên tai"),
    "exam": ("kỳ thi", "thi tốt nghiệp", "thi lại", "thi thử", "thi viên chức", "điểm thi", "điểm 10", "gian lận",
             "đề thi", "bằng giả", "văn bằng", "bằng đại học", "học phí", "bộ gd", "thí sinh", "môn"),
    "medical": ("vắc xin", "vaccine", "ung thư", "thuốc", "dịch bệnh", "ổ dịch", "bùng phát dịch", "sốt xuất huyết", "bệnh viện", "virus", "bộ y tế", "covid", "hiv", "nipah", "ebola", "chữa"),
    "traffic": ("csgt", "cảnh sát giao thông", "phạt nguội", "xe máy", "ô tô", "cao tốc", "nồng độ cồn",
                "giấy phép lái xe", "gplx", "chốt", "biển số", "vượt đèn", "tai nạn giao thông"),
    "food": ("thực phẩm", "tôm", "trứng", "thịt heo", "thịt lợn", "thịt bò", "thịt gà", "thịt chuột", "sữa", "nước mắm", "dưa hấu", "giá đỗ", "bột ngọt", "sầu riêng",
             "rau", "gạo", "nem", "chả", "hàn the", "mì chính", "mì sợi", "trà sữa", "yến", "hạt nêm", "bán trú"),
    "health": ("hiv", "đại dịch", "sức khỏe", "cao su", "ngất"),
    "politics": ("trump", "clinton", "obama", "thượng nghị sĩ", "tns", "chính trị", "quốc hội", "đảng"),
    "conspiracy": ("ăn thịt", "hiến tế", "còn sống", "danh sách", "cửa sập", "bị giết", "cream cheese"),
    "money": ("novaland", "thanh toán", "xăng", "gas", "tiền"),
    "celebrity": ("nghệ sĩ", "beyoncé", "ellen", "hoàng tử", "gates", "zuckerberg"),
    "study": ("sinh viên", "đại học", "ngành", "học", "thi", "tiến sĩ", "đi làm"),
    "spiritual": ("con giáp", "hoàng đạo", "tử vi", "phong thủy", "tài lộc", "vận mệnh", "âm lịch", "kiêng", "các cụ dặn"),
    "family": ("mẹ chồng", "con dâu", "nàng dâu", "ly hôn", "ngoại tình", "nhà chồng", "mẹ vợ", "con rể"),
    "strange": ("ufo", "ngoài hành tinh", "vật thể lạ", "bí ẩn", "kỳ lạ", "kì lạ", "khổng lồ", "sinh vật", "lời nguyền"),
    "folk_health": ("bài thuốc", "thần dược", "thải độc", "giảm cân", "đông y", "sống thọ", "đừng ăn", "mọc dại",
                    "vị thuốc"),
    "luck": ("đào được", "nhặt được", "dò kim loại", "kho báu", "trúng độc đắc", "vé số", "hũ vàng", "cổ vật"),
    "lifehack": ("sai lầm", "nhiều người mắc", "mẹo vặt", "ít ai biết", "công dụng", "đừng vứt"),
    "conspiracy": ("thuyết âm mưu", "âm mưu", "che giấu", "sự thật về", "bí mật", "vũ khí sinh học"),
    "sport": ("bóng đá", "đội tuyển", "cầu thủ", "trận đấu", "huấn luyện viên", "bàn thắng", "sea games"),
    "tech": ("iphone", "điện thoại", "facebook", "zalo", "tiktok", "ứng dụng", "hacker", "smartphone"),
}


TOPIC_KIND = {"thi cử – giáo dục": "exam", "thiên tai – mưa lũ": "disaster", "y tế – dịch bệnh": "medical",
              "giao thông – csgt": "traffic", "an toàn thực phẩm": "food", "bắt cóc trẻ em": "child",
              "lừa đảo – mạo danh": "scam",
              "tâm linh – tử vi": "spiritual", "gia đình – mẹ chồng nàng dâu": "family",
              "chuyện lạ – ufo – bí ẩn": "strange", "mẹo sức khỏe – chữa bệnh dân gian": "folk_health",
              "làm giàu – vàng – đại gia": "money", "showbiz – người nổi tiếng": "celebrity",
              "y tế & dịch bệnh": "medical", "giao thông & csgt": "traffic", "thiên tai & mưa lũ": "disaster",
              "lừa đảo & mạo danh": "scam", "thi cử & giáo dục": "exam", "thực phẩm bẩn vn": "food",
              "bắt cóc trẻ em vn": "child",
              "của trời cho – đào được vàng, trúng số": "luck", "mẹo vặt – 'sai lầm nhiều người mắc'": "lifehack",
              "covid-19 – cách ly, tin đồn dịch": "medical", "thuyết âm mưu – sự thật bị che giấu": "conspiracy",
              "bóng đá – thể thao": "sport", "công nghệ – điện thoại, mạng xã hội": "tech",
              "giá cả – xăng dầu, tiêu dùng": "money", "bất động sản – sốt đất": "money",
              "việc làm – lương, công nhân": "money", "nông sản – giải cứu": "food"}


def post_kind(post: dict) -> str:
    text = (post.get("title", "") + " " + post.get("topic", "") + " " + post.get("verdict", "")).lower()
    pref = TOPIC_KIND.get(str(post.get("topic", "")).lower())
    best, score = "general", 0
    for k, keys in KINDS.items():
        s = sum(1 for w in keys if w in text) + (2 if k == pref else 0)
        if s > score:
            best, score = k, s
    return best


SUPPORT = {
    "general": ["Thật không thể tin được", "Ghê thật sự", "Share cho mọi người cùng biết", "Đọc mà sốc luôn",
                "Thời buổi gì không biết nữa", "Chuẩn luôn, mình cũng nghe nói vậy", "Trời ơi thật hả"],
    "ai_image": ["Ảnh rõ thế này còn chối gì nữa", "Bằng chứng rành rành", "Lộ hết rồi nhé", "Giờ mới biết bộ mặt thật"],
    "child": ["Các mẹ cẩn thận nhé, đưa đón con tận nơi", "Sợ quá, mai không cho con tự đi học nữa",
              "Share mạnh để phụ huynh cảnh giác", "Khu mình cũng nghe đồn có xe lạ",
              "Dặn con không đi theo người lạ, không nhận quà của ai hết", "Đọc mà run tay, con mình bằng tuổi đó",
              "Trường con mình cũng vừa nhắc phụ huynh", "Thà cẩn thận thừa còn hơn mất con",
              "Hôm qua đầu ngõ nhà mình cũng có người lạ hỏi đường", "Bắt được phải xử thật nặng",
              "Nhóm phụ huynh lớp mình cũng đang bàn chuyện này", "Mấy bà nội ngoại trông cháu chú ý nhé",
              "Dặn con không nhận kẹo, nước uống của người lạ", "Clip rõ thế kia còn gì nữa"],
    "accident": ["Thương các nạn nhân quá", "Cầu mong mọi người bình an", "Đèo đó nguy hiểm lắm, năm nào cũng có vụ",
                 "Xót xa quá"],
    "scam": ["Mọi người cảnh giác nhé", "May mà đọc được bài này", "Nhà mình suýt dính rồi đấy",
             "Lừa đảo giờ tinh vi quá", "Share cho bố mẹ đọc ngay", "Nhà nước phát tiền thật à, link đâu vậy",
             "Bạn mình mất mấy chục triệu vì vụ này rồi", "Nghe máy thôi cũng mất tiền, sợ thật"],
    "disaster": ["Thương bà con vùng lũ quá", "Ai ở gần đó sơ tán ngay đi", "Cầu mong mọi người bình an",
                 "Số tài khoản ủng hộ ở đâu vậy mọi người", "Nhà mình ở hạ du, lo quá", "Share gấp cho ai ở khu đó",
                 "Ông bà mình ở quê, gọi mãi không được"],
    "exam": ["Biết ngay mà, điểm vậy sao bình thường được", "Thi cử kiểu này thì học làm gì nữa",
             "Thương mấy bạn học thật", "Phải hủy kết quả, thi lại hết", "Chỗ mình cũng nghe đồn y vậy",
             "Bằng cấp giờ mua được hết"],
    "medical": ["Share cho bố mẹ biết với", "Nhà mình đang áp dụng, thấy đỡ thật", "Bác sĩ bệnh viện không nói đâu",
                "Sợ quá, có nên đi xét nghiệm không", "Thuốc tây độc lắm, dùng đồ tự nhiên cho lành",
                "Bộ Y tế giấu thì có"],
    "traffic": ["Phạt kiểu này thì dân sống sao nổi", "Biết ngay mà, lại tận thu", "Thôi từ giờ để xe ở nhà",
                "Quay lại hết đi mọi người, có bằng chứng", "Ai đi đường này né ra nhé", "Luật gì mà thay đổi liên tục",
                "Thương các anh làm nhiệm vụ quá", "Share cho anh em tài xế biết"],
    "food": ["Từ giờ tự nấu ở nhà cho lành", "Bảo sao dạo này ăn xong thấy khó chịu", "Tẩy chay luôn chỗ đó",
             "Ăn gì cũng sợ, không biết đâu mà lần", "Share cho mấy bà nội trợ biết", "Hèn gì rẻ bất thường",
             "Con mình ăn bán trú, lo quá", "Phải phạt thật nặng mấy chỗ này", "Nhà mình bỏ mua ngoài chợ luôn rồi"],
    "health": ["Kinh khủng thật, từ giờ không dám ăn ngoài nữa", "Phải tẩy chay ngay", "Share cho cả nhà biết"],
    "politics": ["Biết ngay mà", "Giờ thì rõ rồi nhé", "Cả hệ thống bao che cho nhau", "Lộ mặt hết rồi"],
    "conspiracy": ["Mình nói từ lâu rồi mà không ai tin", "Sự thật đang dần lộ ra", "Còn nhiều thứ bị giấu lắm",
                   "Đọc mà nổi da gà"],
    "money": ["Rút tiền ngay đi mọi người", "Biết ngay sắp có biến", "Ai còn ôm thì cẩn thận"],
    "celebrity": ["Không ngờ luôn", "Thần tượng sụp đổ", "Ai mà ngờ được"],
    "spiritual": ["Chuẩn quá, tuổi mình đúng y vậy", "Xin vía may mắn", "Các cụ nói cấm có sai", "Share để lấy lộc",
                  "Năm nay mình phải kiêng thật kỹ"],
    "family": ["Mẹ chồng kiểu này thì chịu", "Đọc mà tức thay", "Y như nhà mình", "Phụ nữ khổ quá",
               "Bỏ ngay cho rồi"],
    "strange": ["Chính phủ giấu hết đấy", "Mình tin là có thật", "Ảnh này rõ thế còn cãi gì", "Rợn người",
                "Khoa học chưa giải thích được đâu"],
    "folk_health": ["Nhà mình áp dụng thấy khỏi thật", "Lưu lại cho bố mẹ", "Thuốc tây hại lắm, dùng cái này",
                    "Ông bà xưa toàn chữa vậy", "Share cho người cần"],
    "study": ["Chuẩn quá", "Đúng thực tế luôn", "Mình cũng y vậy", "Đọc mà thấy mình trong đó"],
    "luck": ["Số hưởng thật", "Xin vía đổi đời", "Mai mình cũng đi đào thử", "Ở hiền gặp lành mà",
             "Share để lấy lộc"],
    "lifehack": ["Giờ mới biết, bao năm làm sai", "Lưu lại ngay", "Mẹo hay quá, share cho mọi người",
                 "Nhà mình làm thử thấy đúng thật", "Tag cả nhà vào đọc"],
    "conspiracy": ["Mình nghi từ lâu rồi", "Báo chính thống không bao giờ đưa đâu", "Share nhanh trước khi bị xoá",
                   "Mở mắt ra đi mọi người", "Chuyện này có người biết mà không dám nói"],
    "sport": ["Quá đỉnh luôn", "Tự hào quá", "Trận này đá hay thật", "Nghe nói nội bộ có chuyện đấy",
              "Biết ngay mà"],
    "tech": ["Máy mình cũng bị y vậy", "Cập nhật ngay kẻo mất tài khoản", "Share cho mọi người cảnh giác",
             "Thảo nào dạo này máy lag"],
}
REFUTE = {
    "general": ["Nguồn đâu bạn?", "Tin này sai rồi, báo chính thống đính chính rồi", "Đừng share lung tung nữa",
                "Câu view thôi mọi người ơi", "Đọc kỹ trước khi tin nhé"],
    "ai_image": ["Ảnh AI rõ mồn một, nhìn ngón tay kìa", "Ảnh ghép mà cũng tin", "Có watermark AI kìa",
                 "Tra ngược ảnh là ra ngay"],
    "child": ["Công an xác minh rồi, không có vụ nào hết", "Đừng gây hoang mang nữa",
              "Tin đồn kiểu này năm nào cũng có", "Đăng tin chưa kiểm chứng bị phạt đấy nhé",
              "Lần trước cũng đồn y vậy rồi người ta bị đánh oan", "Cảnh giác thì được nhưng đừng tự xử người lạ",
              "Bài này có số tài khoản kêu gọi tiền, lừa đảo đó", "Ảnh này mình thấy ở bài cũ từ mấy năm trước rồi",
              "Báo công an xã đi, đừng share lên mạng", "Trang này chuyên đăng tin câu view",
              "Thuốc mê gì mà ngửi phát ngất ngay, phim à", "Clip cắt mất đoạn đầu rồi, xem bản đầy đủ đi"],
    "accident": ["Công an bác rồi, tin bịa", "Không có vụ nào hết, ảnh cũ ghép vào", "Câu view trên nỗi đau người khác"],
    "scam": ["Tin giả nhé, Cục An toàn thông tin bác rồi", "Nghe cuộc gọi không mất tiền được đâu",
             "Công an không bao giờ làm việc qua điện thoại", "Không bấm link, không đưa OTP là xong",
             "Ngân hàng không gửi link qua tin nhắn đâu", "Tin nhắn chuỗi kiểu này toàn bịa"],
    "disaster": ["Ảnh AI đó, nhìn tay chân kìa", "Ban chỉ huy PCTT thông báo đê vẫn an toàn rồi",
                 "Video cũ từ năm ngoái", "Chỉ ủng hộ qua MTTQ hoặc Hội Chữ thập đỏ thôi", "Đừng share kiểu này, người ta hoảng",
                 "Fanpage mạo danh đó, đừng chuyển khoản"],
    "exam": ["Sở rà soát rồi, không có gì bất thường", "Người ta học giỏi thật thì sao", "Đừng vơ đũa cả nắm",
             "Chờ kết luận chính thức đã", "Bộ có thông báo đâu mà đồn", "Đăng tin đùa vậy bị phạt đấy"],
    "medical": ["Bộ Y tế bác rồi", "Đi khám bác sĩ đi, đừng tin mấy bài này", "Nghiên cứu gốc không nói vậy",
                "Bỏ điều trị theo mấy cái này là mất cơ hội sống", "Trang bán hàng đội lốt chia sẻ sức khỏe",
                "Chưa có ca nào ở VN, đừng hoang mang"],
    "traffic": ["Cục CSGT bác rồi, đọc nghị định gốc đi", "Ảnh AI mà cũng tin", "Tin cũ từ mấy năm trước rồi",
                "Đi đúng luật thì sợ gì phạt", "Trang này chuyên câu view chửi CSGT", "Nghị định có công khai trên cổng thông tin mà",
                "Clip cắt mất đoạn đầu, xem bản đầy đủ đi"],
    "food": ["Sở bác rồi, video cũ cắt ghép thôi", "Làm giả còn đắt hơn hàng thật, vô lý", "Đừng phá nông dân nữa",
             "Clip này từ mấy năm trước rồi", "Câu view kiểu này làm giá rớt thảm", "Kiểm nghiệm có kết quả đâu mà nói",
             "Bôi nhọ đặc sản địa phương à", "Tin kiểu này tuần nào cũng có"],
    "health": ["Sở Y tế khẳng định bịa đặt rồi", "Làm gì có chuyện đó", "Bôi nhọ người ta à"],
    "politics": ["Fact-check rồi, sai bét", "Có tên trong hồ sơ đâu có nghĩa là phạm tội",
                 "Đọc nguồn gốc đi rồi hãy nói"],
    "conspiracy": ["Thuyết âm mưu thôi", "Đọc tài liệu gốc đi, không có chuyện đó",
                   "Mấy trang này chuyên câu view"],
    "money": ["Tin đồn thất thiệt, công an vào cuộc rồi", "Đừng gây hoảng loạn"],
    "celebrity": ["Phía người ta phủ nhận rồi", "Đừng tin mấy trang lá cải"],
    "spiritual": ["Mê tín vừa thôi", "Tử vi toàn nói chung chung", "Đọc cho vui thôi đừng tin"],
    "family": ["Chuyện bịa để câu view thôi", "Trang lá cải viết đấy", "Nghe một phía sao biết"],
    "strange": ["Ảnh ghép mà", "Trang lá cải bịa đấy", "Khoa học giải thích lâu rồi"],
    "folk_health": ["Đi khám bác sĩ đi, đừng tự chữa", "Không có bằng chứng khoa học", "Coi chừng ngộ độc"],
    "study": ["Không phải ai cũng vậy đâu", "Vơ đũa cả nắm", "Chỗ mình khác hoàn toàn"],
    "luck": ["Chuyện bịa để câu view", "Ảnh cũ từ nước ngoài, ghép tên địa phương vào", "Đào được cổ vật phải nộp nhà nước nhé"],
    "lifehack": ["Làm theo là hỏng đồ đấy", "Mẹo này sai, nhà sản xuất hướng dẫn khác", "Trang câu view chép lại thôi"],
    "conspiracy": ["Nguồn đâu mà nói chắc thế", "Thuyết âm mưu thì cái gì cũng giải thích được",
                   "Đọc báo chính thống đi bạn", "Ảnh cắt ghép, tìm ảnh gốc là ra"],
    "sport": ["Tin đồn thôi, chờ thông báo chính thức", "Trang này hay bịa chuyện cầu thủ lắm", "Tỉ số sai rồi ad"],
    "tech": ["Tin cũ từ năm nào rồi", "Hãng đã đính chính rồi nhé", "Đừng bấm link lạ trong bài này"],
}
NEUTRAL = ["Hóng", "Ủa thật hả?", "Có ai xác minh chưa?", "Chấm hóng diễn biến", "Theo dõi", "Lưu lại đọc sau",
           "Vậy cuối cùng thật hay giả?", "Đang theo dõi"]
TAG = ["{tag} vào đây xem nè", "{tag} ơi đọc cái này", "{tag} thấy chưa", "{tag} hóng"]
REPLY_AGREE = ["Chuẩn", "Đồng ý với bạn", "Đúng vậy", "Chuẩn không cần chỉnh", "+1", "Nói hay"]
REPLY_DISAGREE_TO_SUPPORT = ["Bạn đọc kỹ chưa?", "Có nguồn không mà nói chắc vậy", "Bạn bị lừa rồi",
                             "Tin giả mà cũng tin", "Báo chính thống bác rồi bạn ơi"]
REPLY_DISAGREE_TO_REFUTE = ["Không có lửa làm sao có khói", "Bạn bênh làm gì vậy", "Chờ đó rồi xem",
                            "Ai biết được, cứ cẩn thận vẫn hơn", "Ý kiến cá nhân thôi bạn"]
REPLY_TO_QUESTION = {"support": ["Thật đấy, báo đăng rồi", "Thật mà, nhiều người share lắm", "Có thật nha"],
                     "refute": ["Tin giả đó bạn", "Bác bỏ rồi bạn ơi", "Không có đâu, đọc báo chính thống đi"],
                     "neutral": ["Mình cũng đang thắc mắc", "Chờ công an xác minh đã", "Hóng cùng",
                                 "Chưa thấy báo nào đăng"]}
SERIOUS = ("accident", "child", "health", "disaster", "medical")
EMOJI_BY_STANCE = {"support": ["😱", "😢", "😡", "🙏", "💔", "😳"], "refute": ["🤔", "🙄", "👎", "😑"],
                   "neutral": ["🤔", "😳", "👀"]}
SHARE_SUPPORT = ["Mọi người cẩn thận!!", "Share cho ai chưa biết", "Kinh khủng", "Ai ở gần đó chú ý nhé",
                 "Không thể tin nổi", ""]
SHARE_DEBUNK = ["TIN GIẢ nhé mọi người, đừng share nữa", "Cảnh báo: thông tin này đã bị bác bỏ",
                "Đây là tin bịa đặt, đọc kỹ trước khi chia sẻ", "Fact-check: sai sự thật"]
EMOJI = ["😱", "😢", "😡", "🤔", "😂", "🙏", "👍", "💔", "😳"]


def _teen(s: str) -> str:
    rep = [("không", "ko"), ("Không", "Ko"), ("được", "đc"), ("vậy", "z"), ("gì", "j"), ("biết", "bít"),
           ("quá", "quá trời"), ("mọi người", "mn"), ("Mọi người", "Mn"), ("với", "vs"), ("thôi", "thui")]
    for a, b in rep:
        s = s.replace(a, b)
    return s.lower()


def style_text(s: str, style: str, rnd: random.Random, stance: str = "neutral", kind: str = "general") -> str:
    if not s:
        return s
    if style == "hai" and kind in SERIOUS:
        style = "thuong"
    if style == "teen":
        s = _teen(s)
        if rnd.random() < 0.4:
            s += " =))" if rnd.random() < 0.5 else " :((("
    elif style == "nghiem":
        s = s[0].upper() + s[1:]
        if s[-1] not in ".?!":
            s += "."
    elif style == "hai":
        s += rnd.choice([" =)))", " :v", " 🤣", " kkk"])
    else:
        if rnd.random() < 0.35:
            s += " " + rnd.choice(EMOJI_BY_STANCE.get(stance, EMOJI))
    return re.sub(r"\s+", " ", s).strip()


def comment(post: dict, kind: str, stance: str, style: str, rnd: random.Random, tag_name: str | None = None) -> str:
    if stance == "neutral":
        if tag_name and rnd.random() < 0.35:
            return style_text(rnd.choice(TAG).format(tag="@" + tag_name), style, rnd, stance, kind)
        return style_text(rnd.choice(NEUTRAL), style, rnd, stance, kind)
    bank = SUPPORT if stance == "support" else REFUTE
    pool = bank.get(kind, []) + bank["general"]
    if stance == "refute" and post.get("credibility", 0.5) >= 0.5:
        pool = ["Nguồn đâu bạn?", "Chưa chắc đâu", "Đọc kỹ trước khi tin nhé", "Mình thấy hơi phóng đại",
                "Không phải ai cũng vậy đâu"]
    return style_text(rnd.choice(pool), style, rnd, stance, kind)


def reply(stance: str, parent_stance: str, style: str, rnd: random.Random, kind: str = "general") -> str:
    if parent_stance == "neutral":
        pool = REPLY_TO_QUESTION[stance]
    elif stance == parent_stance:
        pool = REPLY_AGREE
    elif stance == "neutral":
        pool = REPLY_TO_QUESTION["neutral"]
    else:
        pool = REPLY_DISAGREE_TO_SUPPORT if parent_stance == "support" else REPLY_DISAGREE_TO_REFUTE
    return style_text(rnd.choice(pool), style, rnd, stance, kind)


def share_caption(debunk: bool, style: str, rnd: random.Random, kind: str = "general") -> str:
    return style_text(rnd.choice(SHARE_DEBUNK if debunk else SHARE_SUPPORT), style, rnd,
                      "refute" if debunk else "support", kind)
