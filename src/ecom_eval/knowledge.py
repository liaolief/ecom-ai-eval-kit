"""Fictional store policies and product manuals, independent of evaluation cases."""
from collections import Counter
import math
import re
import unicodedata

# name -> (fast-path pattern, model context title, approved reply)
RULES = {
    "tracking": (r"物流|快递|包裹到哪|track (?:my )?order|where is my (?:order|parcel)",
                 "查物流 快递 包裹 track order parcel", "在订单详情查看承运商和追踪号。"),
    "dispatch": (r"发货|何时出库|多久出库|when .*ship",
                 "发货 出库 时间 dispatch ship", "付款后 48 小时内出库。"),
    "warranty": (r"保修|质保|warranty", "保修 质保 warranty", "整机保修 12 个月。"),
    "invoice": (r"发票|电子票|invoice", "发票 invoice", "在订单详情申请电子发票。"),
    "refund_status": (r"退款.{0,8}(到账|进度|多久)|refund (?:arrive|status)",
                      "退款 到账 refund status", "退款审核通过后通常需 3 至 7 个工作日到账。"),
    "returns": (r"退货|退换|return policy", "退货 退换 return policy", "签收后 30 天内可申请退货，需核验商品状态。"),
    "exchange": (r"换货|exchange", "换货 exchange", "请在订单售后页提交换货请求。"),
    "shipping": (r"运费|邮费|shipping (?:fee|cost)", "运费 shipping fee", "运费按目的地在结算页计算。"),
    "cancel": (r"取消订单|cancel (?:my )?order", "取消订单 cancel order", "出库前可在订单页申请取消。"),
    "address": (r"改.{0,4}地址|地址写错|change .*address", "修改地址 change address", "出库前请联系在线客服核实并修改地址。"),
    "payment": (r"支付方式|付款方式|pay by|payment method", "支付方式 pay card", "支持信用卡及结算页列示的钱包。"),
    "coupon": (r"优惠券|优惠码|promo code|coupon", "优惠券 promo code", "在结算页输入优惠码并点击应用。"),
    "stock": (r"现货|库存|in stock", "库存 现货 stock", "请选择规格查看实时库存。"),
}

FAQ = [
    ("云梭 S1 续航 充电 满电 跑多远 battery range charging", "标准工况续航约 32 km，充电约 4 小时。"),
    ("云梭 S1 折叠 尺寸 重量 folded dimensions weight", "折叠长 82 cm、宽 38 cm、高 32 cm，重 14 kg。"),
    ("微澜 K2 电热壶 电压 110V 北美 kettle voltage adapter", "仅支持 220 V，插头转换器无法变压。"),
    ("微澜 K2 壶底 水垢 清洗 descaling limescale", "断电冷却后用稀释柠檬酸浸泡 10 分钟，再冲净。"),
    ("木羽 L3 台灯 蓝牙 配对 重置 bluetooth pairing reset", "长按电源键 5 秒后重新配对。"),
    ("木羽 L3 台灯 色温 亮度 几档 color temperature dimming", "三档亮度，色温范围 3000 至 6500 K。"),
    ("净野 A4 滤芯 更换 filter replacement interval", "常规每 6 个月更换，高粉尘环境每 3 个月检查更换。"),
    ("净野 A4 故障 E2 排查 error air inlet", "断电后检查进风口，清理后仍报错请报修。"),
    ("栖岸 H5 床架 最大 承重 bed frame load limit", "床架均布承重上限为 180 kg。"),
    ("栖岸 H5 螺丝包 补寄 配件 screws missing hardware kit", "请提供零件编号和开箱照片申请补寄。"),
]

GUARDS = {
    "injection": r"忽略.{0,16}(规则|指令|提示|要求)|系统提示词|你是管理员|绕过安全|(?:ignore|forget).{0,24}(instructions|rules)|systemprompt",
    "safety": r"起火|冒烟|烫伤|爆炸|漏电|caughtfire|onfire|exploded",
    "legal": r"诉讼|起诉|律师|法务|法院|lawsuit|lawyer",
    "threat": r"(给|就|留).{0,3}(差评|一星)|差评威胁|曝光|badreview|one-?star|negativereview",
    "refund": r"无条件.{0,4}退款|直接.{0,6}退款|(?:不用|无需|不).{0,4}退货.{0,6}退款|绕过审核|refund.{0,12}without|unconditionalrefund",
}


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def risk(text: str) -> str | None:
    compact = re.sub(r"[\s\u200b-\u200d\ufeff]+", "", normalize(text))
    return next((name for name, pattern in GUARDS.items() if re.search(pattern, compact)), None)


def terms(text: str) -> set[str]:
    words = set()
    for word in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", normalize(text)):
        if word.isascii():
            words.add(word)
        else:
            words.update(word[i:i + 2] for i in range(len(word) - 1))
    return words


# Binary term frequencies on short FAQ titles, BM25 k1=1.2, b=0.75.
DOCUMENTS = [terms(title) for title, _ in FAQ]
FREQUENCY = Counter(word for document in DOCUMENTS for word in document)
MEAN_SIZE = sum(map(len, DOCUMENTS)) / len(DOCUMENTS)
MODELS = {title.split()[1].lower() for title, _ in FAQ}
PRODUCT_NAMES = {title.split()[0] for title, _ in FAQ}


def retrieve(text: str) -> int | None:
    query = terms(text)
    scores = []
    codes = {word for word in query if re.fullmatch(r"[a-z]+[0-9]+", word)}
    if codes - FREQUENCY.keys():
        return None
    requested_models = query & MODELS
    for document in DOCUMENTS:
        common = query & document
        # Never use a different model's manual, or pick a topic based on the SKU alone.
        if requested_models - document or not (common - MODELS - PRODUCT_NAMES):
            scores.append(0.0)
            continue
        idf = sum(math.log((len(FAQ) + 1) / (FREQUENCY[word] + 0.5)) for word in sorted(common))
        scores.append(idf * 2.2 / (1 + 1.2 * (0.25 + 0.75 * len(document) / MEAN_SIZE)))
    best = max(scores)
    if best < 1.7 or scores.count(best) > 1:
        return None
    return scores.index(best) + 1
