"""Join the Tatoeba exports into English -> Chinese (simplified) sentence pairs.

    python -I prep.py <data_dl dir>    ->  pairs.tsv  (english \t chinese), plus a held-out test split

Tatoeba data: CC-BY 2.0 FR, https://tatoeba.org
"""
import bz2
import csv
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DL = Path(sys.argv[1])

# characters that only appear in traditional Chinese (common ones); a sentence holding any of them is traditional
TRAD = set("們個這來說會對時為嗎經過還開問學書車東電話見現長門間點聽讀寫關讓給該沒歡發動後裡麼樣種兩別實"
           "聲氣與從將當萬無頭題體當號應覺買賣錢飯館醫歲幾歷戰國華語認識誰辦場當處愛紙務難熱魚鳥馬龍風雲"
           "時間標準習慣親記錄紅綠藍黃線紙鐘錶飛機場貓狗雞鴨葉燈燒熱邊遠運達選還這進連過遊適錯鐵銀鏡"
           "條業極樂權樹橋檢歡殺氣決況淨湯滿漢濕灣災無爭爺牆獨獲現瑪產畫當瘋發盡監盤眾矯礎禮積稱窮競筆"
           "簡範築簽籃級紀約級紙終組結絕統絲經綁綠網緊緒線練總績續罰習聞聯聰職聽肅腦腳臉臨興舉舊艱藝蘋蘭"
           "處號蟲術衛衝補裝製複襯見規視覽觀觸訂計討訓記訪設許訴診詞試詩話該詳認誌語誤說請諒論諸謀謂講謝"
           "證識譯議護讀變讓豐貝負財貧貨販貪貴貸費貼賀資賊賓賞賠賢質購賽贈贊贏趕趙車軍軟較載輕輛輩輪輸辦"
           "農邊遞遲遺邏郵鄉鄰醜醫釋針鈔鈴銷鋼錄錢錯鍵鍋鎖鎮長門閉開閒間閱闆關陣陽隊階際隨險隱雖雙雜雞離"
           "難電霧靜韓頁頂項順須預頓頗領頭頻顆題額顏願顧類顯風飛飯飲飽飾餅養餐館饅首馬駕駛騎騙驗驚髮鬆鬥"
           "鬧魚鮮鳥鴉鴨鵝麗麥黃點齊齒龍龜")


def read(name):
    with bz2.open(DL / name, "rt", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            yield row


links = [(int(a), int(b)) for a, b in read("cmn-eng_links.tsv.bz2")]
zh = {int(i): t for i, _, t in read("cmn_sentences.tsv.bz2")}
want = {b for _, b in links}
en = {}
for i, _, t in read("eng_sentences.tsv.bz2"):
    if int(i) in want:
        en[int(i)] = t

pairs, trad = set(), 0
for z, e in links:
    if z not in zh or e not in en:
        continue
    c, s = zh[z].strip(), en[e].strip()
    if any(ch in TRAD for ch in c):
        trad += 1
        continue
    if len(s.split()) > 14 or len(c) > 24 or not re.search(r"[一-鿿]", c):
        continue
    pairs.add((s, c))

pairs = sorted(pairs)
random.seed(0)
ens = sorted({s for s, _ in pairs})
random.shuffle(ens)
test_en = set(ens[:1000])                               # whole English sentences held out, never seen in training
train = [p for p in pairs if p[0] not in test_en]
test = [p for p in pairs if p[0] in test_en]
for name, rows in [("pairs_train.tsv", train), ("pairs_test.tsv", test)]:
    (HERE / name).write_text("".join(f"{s}\t{c}\n" for s, c in rows), encoding="utf-8")
print(f"links {len(links)}, traditional dropped {trad}, kept {len(pairs)} pairs: train {len(train)}, test {len(test)}")
for s, c in random.sample(train, 8):
    print(f"  {s}  ->  {c}")
