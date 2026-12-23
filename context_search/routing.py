import re
import unicodedata
from dataclasses import dataclass


SERVICES = {
    "color": r"окрашив|покрас|окрасить|цвет волос|осветлен|балаяж",
    "haircut": r"стриж|подстрич|пострич|укоротить волосы|сф[- ]?hc[- ]?02|sf[- ]?hc[- ]?02",
    "manicure": r"маникюр|гель[ -]?лак|старое покрытие.*рук|ногти на руках",
    "pedicure": r"педикюр|ногти на ногах|стоп",
    "brows": r"бров|бровист",
    "lash": r"ресниц|sf[- ]?la[- ]?01",
}

TOPICS = {
    "duration": r"сколько (?:времени|часов|минут)|длител|длится|долго|продолжител|заложить времени|успею|по времени|займет|рассчитывать по времени",
    "price": r"цен[ауые]|ценник|стоимост|стоит|сколько (?:выйдет|денег|берете|платить)|прайс|какой бюджет|расценк|дороже|дешевле|во сколько обойд",
    "preparation": r"подготов|перед (?:визитом|сеансом|процедурой|стрижкой|окрашиванием)|до (?:визита|сеанса|процедуры)|заранее (?:мыть|снять|прислать)|приходить с|прийти с|без туши|без макияжа|смыть (?:тушь|лак)|нужно (?:ли )?(?:мыть|снять|прислать|распаривать)|что .*принести",
    "aftercare": r"уход|ухажив|сохранить цвет|после (?:окрашивания|стрижки|маникюра|педикюра|процедуры|ламинирования|коррекции)|мыть после|уложить дома|защитить .*покрытие",
    "booking": r"как .*записа|для записи|оформляется запис|записаться.*подтверж|подтвержд.*запис",
    "reschedule": r"перенос|перенест|перезапис|сдвинуть|передвинуть|другой день|поменять (?:день|дату|время)|сменить (?:дату|время)|переоформить визит",
    "cancel": r"отмен|аннулир|снять запись|отказаться от визита|больше не приду",
    "late": r"опозд|опаздыв|задержива|не успеваю к",
    "reminder": r"напомин|уведомлен",
    "hours": r"часы работы|график работы|по выходным|с каких .*работ|до скольк|когда открыва|во сколько открыва|суббот|воскресень",
    "location": r"адрес|находитесь|куда (?:ехать|идти|заходить)|как (?:найти|доехать|добраться)|какой этаж|где вход|с какой стороны вход|улиц|садов",
    "parking": r"парков|паркинг|машину|автомобил|оставить авто",
    "payment": r"оплат|платеж|сбп|наличн|банковск.*карт|картой|переводом",
    "gift": r"сертификат|подарочн",
    "consultation": r"консультаци|обсудить (?:форму|услугу|варианты)|поговорить с мастером",
    "visit": r"первый (?:визит|раз)|впервые|на стойке|когда подойти|за сколько .*прийти",
    "contacts": r"контакт|позвонить|номер .*салон|телефон|как .*свя[зж]|куда .*написать",
    "service-list": r"какие услуги|список услуг|каталог услуг|что (?:у вас )?делаете|какие процедуры",
}

SERVICE_TOPICS = {"duration", "price", "preparation", "aftercare"}
HANDOFF = re.compile(
    r"беремен|кормлю груд|лактаци|аллерги|аллерген|раздражен|ожог|"
    r"\bран(?:а|ы|ка|ки|ок|ами)\b|порез|кровоточ|"
    r"противопоказан|принимаю (?:лекар|препарат)|диабет|дерматит|после операции|"
    r"жалоб|претензи|компенсаци|возврат денег|вернуть деньги|верните деньги|"
    r"испортили|обманули|недовол|хамств|плохо (?:сделал|выполн)|"
    r"пожар|эваку|мастер не приш|мастер не яв|отключили (?:свет|воду)"
)
LIVE = re.compile(
    r"свободн[а-я]* (?:слот|врем|мест|окн)|есть (?:ли )?(?:время|окно|место|запись)|"
    r"кто (?:свободен|работает)|запиши(?:те)? меня|забронируй|"
    r"подтверди(?:те)? мою|проверь(?:те)? мою|во сколько (?:у меня|моя запись)|"
    r"перенеси(?:те)? мою|отмени(?:те)? мою|точное время моего"
)
PERSONAL = re.compile(r"мо[яюей] (?:запис|брон|визит)|заказ номер|по номеру телефона")
CATALOG_QUESTION = re.compile(r"у вас (?:есть|делают)|(?:вы )?делаете ли|предлагаете ли|можно у вас сделать")
GENERIC_SERVICE = re.compile(r"эт[ауой][а-я]* (?:услуг|процедур)|мою процедур|по этой услуге|после нее|к ней")
ARTICLE = re.compile(r"\b(?:sf[- ]?[a-z]{2}[- ]?\d{2})\b")
COMPOUND = re.compile(r"\b(?:и|или|плюс|затем|а также)\b")
DASHES = str.maketrans("‐‑‒–—−", "------")


@dataclass(frozen=True)
class QueryPlan:
    services: frozenset[str]
    topics: frozenset[str]
    status: str | None = None
    reason: str | None = None
    article: str | None = None
    compound: bool = False


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").translate(DASHES)


def plan_query(query: str, selected_service: str | None) -> QueryPlan:
    normalized = normalize(query)
    services = frozenset(key for key, pattern in SERVICES.items() if re.search(pattern, normalized))
    topics = frozenset(key for key, pattern in TOPICS.items() if re.search(pattern, normalized))
    if "gift" in topics:
        topics = topics - {"price"}
    if "service-list" in topics:
        topics = topics - SERVICE_TOPICS
    if selected_service and not services:
        services = frozenset({selected_service})
    found_article = ARTICLE.search(normalized)
    article = found_article.group() if found_article else None

    if HANDOFF.search(normalized):
        return QueryPlan(services, topics, "needs_handoff", "requires_staff_review")
    if LIVE.search(normalized) or PERSONAL.search(normalized):
        return QueryPlan(services, topics, "no_match", "requires_booking_data")
    if len(services) > 1 and re.search(r"\bили\b", normalized) and not re.search(
        r"сравни|разниц|дешевле|дороже|что быстрее", normalized
    ):
        return QueryPlan(services, topics, "needs_clarification", "service_choice")
    if not services and topics and topics <= SERVICE_TOPICS and (
        len(normalized.split()) <= 5 or GENERIC_SERVICE.search(normalized)
    ):
        return QueryPlan(services, topics, "needs_clarification", "service_required")
    if not services and not topics and CATALOG_QUESTION.search(normalized):
        return QueryPlan(services, topics, "no_match", "unknown_catalog_item")
    compound = normalized.count("?") > 1 or bool(COMPOUND.search(normalized))
    return QueryPlan(services, topics, article=article, compound=compound)
