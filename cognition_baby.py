from dataclasses import dataclass, field
from typing import List, Optional


MAX_WORDS = 25000
MAX_CATES = 300
MAX_PATTERNS = 8000
MAX_FEATURES = 15

WEIGHT_UP = 0.2
WEIGHT_DOWN = 0.05
INIT_WEIGHT = 0.5
VAGUE_WEIGHT = 0.1
INIT_MATCH = 0.6
VAGUE_MATCH = 0.1
MATCH_UP = 0.1
WEIGHT_THRESHOLD = 0.3


@dataclass
class Word:
    name: str = ""
    features: List[str] = field(default_factory=list)
    weight: float = 0.0
    feature_num: int = 0
    is_used: bool = False
    is_vague: bool = False

    def __post_init__(self):
        if not self.features:
            self.features = [""] * MAX_FEATURES


@dataclass
class Category:
    name: str = ""
    core_feat: str = ""
    word_ids: List[int] = field(default_factory=list)
    word_num: int = 0
    is_used: bool = False

    def __post_init__(self):
        if not self.word_ids:
            self.word_ids = [-1] * MAX_WORDS


@dataclass
class Pattern:
    cate_comb: str = ""
    word_id1: int = -1
    word_id2: int = -1
    match_rate: float = 0.0
    is_used: bool = False
    is_vague: bool = False


class CognitionBaby:
    def __init__(self):
        self.word_lib: List[Word] = [Word() for _ in range(MAX_WORDS)]
        self.cate_lib: List[Category] = [Category() for _ in range(MAX_CATES)]
        self.pattern_lib: List[Pattern] = [Pattern() for _ in range(MAX_PATTERNS)]
        self.cur_word_num = 0
        self.cur_cate_num = 0
        self.cur_pattern_num = 0
        self.cur_mode = 0
        self.is_vague_enable = False

    def find_word(self, w: str) -> int:
        for i in range(MAX_WORDS):
            if self.word_lib[i].is_used and self.word_lib[i].name == w:
                return i
        return -1

    def add_word(self, w: str, feat: str, is_vague: bool) -> int:
        if self.cur_word_num >= MAX_WORDS:
            print("错误：词库已达上限，无法添加新词！")
            return -1
        for i in range(MAX_WORDS):
            if not self.word_lib[i].is_used:
                self.word_lib[i].name = w
                self.word_lib[i].features[0] = feat
                self.word_lib[i].feature_num = 1
                self.word_lib[i].is_used = True
                self.word_lib[i].is_vague = is_vague
                self.word_lib[i].weight = VAGUE_WEIGHT if is_vague else INIT_WEIGHT
                self.cur_word_num += 1
                return i
        return -1

    def find_cate_by_feat(self, feat: str) -> int:
        for i in range(MAX_CATES):
            if self.cate_lib[i].is_used and self.cate_lib[i].core_feat == feat:
                return i
        return -1

    def add_cate(self, feat: str, word_id: int) -> int:
        if self.cur_cate_num >= MAX_CATES:
            print("错误：分类库已达上限，无法添加新分类！")
            return -1
        for i in range(MAX_CATES):
            if not self.cate_lib[i].is_used:
                self.cate_lib[i].core_feat = feat
                self.cate_lib[i].name = feat + "类"
                self.cate_lib[i].word_ids[0] = word_id
                self.cate_lib[i].word_num = 1
                self.cate_lib[i].is_used = True
                self.cur_cate_num += 1
                return i
        return -1

    def find_pattern(self, c1: str, c2: str) -> int:
        comb = c1 + "-" + c2
        for i in range(MAX_PATTERNS):
            if self.pattern_lib[i].is_used and self.pattern_lib[i].cate_comb == comb:
                return i
        return -1

    def add_pattern(self, c1_id: int, c2_id: int, w1_id: int, w2_id: int, is_vague: bool) -> None:
        if self.cur_pattern_num >= MAX_PATTERNS:
            print("错误：模式库已达上限，无法添加新模式！")
            return
        for i in range(MAX_PATTERNS):
            if not self.pattern_lib[i].is_used:
                self.pattern_lib[i].cate_comb = self.cate_lib[c1_id].name + "-" + self.cate_lib[c2_id].name
                self.pattern_lib[i].word_id1 = w1_id
                self.pattern_lib[i].word_id2 = w2_id
                self.pattern_lib[i].is_vague = is_vague
                self.pattern_lib[i].match_rate = VAGUE_MATCH if is_vague else INIT_MATCH
                self.pattern_lib[i].is_used = True
                self.cur_pattern_num += 1
                break

    def check_vague_cognition(self, word: str, feat: str) -> None:
        if not self.is_vague_enable:
            return
        w_id = self.find_word(word)
        if w_id != -1 and self.word_lib[w_id].is_vague:
            for i in range(self.word_lib[w_id].feature_num):
                if self.word_lib[w_id].features[i] == feat:
                    self.word_lib[w_id].is_vague = False
                    self.word_lib[w_id].weight = min(1.0, self.word_lib[w_id].weight + WEIGHT_UP)
                    print(f"✅ 模糊认知验证通过：取消[{word}]的模糊标记，强化记忆！")
                    break

    def process_word(self, word: str, feat: str) -> int:
        w_id = self.find_word(word)
        
        if w_id == -1:
            prompt = f"[学习发问] 首次识别词[{word}]，特征为[{feat}]，对吗？"
            if self.is_vague_enable:
                prompt += "(Y/N/U) U=暂存"
            else:
                prompt += "(Y/N)"
            print(prompt)
            ans = input().strip()
            
            if ans in ('Y', 'y'):
                w_id = self.add_word(word, feat, False)
                print(f"✅ 已添加精准词：{word}-{feat}")
            elif ans in ('N', 'n'):
                print(f"[请补充] 请输入[{word}]的正确特征：")
                correct_feat = input().strip()
                w_id = self.add_word(word, correct_feat, False)
                print(f"✅ 已添加精准词：{word}-{correct_feat}")
            elif self.is_vague_enable and ans in ('U', 'u'):
                w_id = self.add_word(word, feat, True)
                print(f"✅ 已暂存模糊认知：{word}-{feat}，等待后续验证～")
            
            self.check_vague_cognition(word, feat)
        else:
            has_feat = False
            for i in range(self.word_lib[w_id].feature_num):
                if self.word_lib[w_id].features[i] == feat:
                    has_feat = True
                    break
            
            if not has_feat and self.word_lib[w_id].feature_num < MAX_FEATURES:
                prompt = f"[学习发问] 词[{word}]已有特征[{self.word_lib[w_id].features[0]}]，新增[{feat}]，对吗？"
                if self.is_vague_enable:
                    prompt += "(Y/N/U) U=暂存"
                else:
                    prompt += "(Y/N)"
                print(prompt)
                ans = input().strip()
                
                if ans in ('Y', 'y'):
                    self.word_lib[w_id].features[self.word_lib[w_id].feature_num] = feat
                    self.word_lib[w_id].feature_num += 1
                    self.word_lib[w_id].weight = min(1.0, self.word_lib[w_id].weight + WEIGHT_UP)
                    print(f"✅ 已补全特征：{word} - {feat}")
                elif self.is_vague_enable and ans in ('U', 'u'):
                    self.word_lib[w_id].features[self.word_lib[w_id].feature_num] = feat
                    self.word_lib[w_id].feature_num += 1
                    self.word_lib[w_id].is_vague = True
                    print(f"✅ 已暂存模糊特征：{word} - {feat}")
            else:
                self.word_lib[w_id].weight = min(1.0, self.word_lib[w_id].weight + WEIGHT_UP)
        
        return w_id

    def process_corpus(self, word1: str, feat1: str, word2: str, feat2: str) -> None:
        w1_id = self.process_word(word1, feat1)
        w2_id = self.process_word(word2, feat2)

        if w1_id == -1 or w2_id == -1:
            print("❌ 词处理失败，终止本次语料学习！")
            return

        w1_core_feat = self.word_lib[w1_id].features[0]
        w2_core_feat = self.word_lib[w2_id].features[0]
        c1_id = self.find_cate_by_feat(w1_core_feat)
        if c1_id == -1:
            c1_id = self.add_cate(w1_core_feat, w1_id)
            print(f"✅ 已添加分类：{self.cate_lib[c1_id].name}（核心特征：{w1_core_feat}）")
        c2_id = self.find_cate_by_feat(w2_core_feat)
        if c2_id == -1:
            c2_id = self.add_cate(w2_core_feat, w2_id)
            print(f"✅ 已添加分类：{self.cate_lib[c2_id].name}（核心特征：{w2_core_feat}）")

        p_id = self.find_pattern(self.cate_lib[c1_id].name, self.cate_lib[c2_id].name)
        if p_id == -1:
            prompt = f"[学习发问] 提炼新模式[{self.cate_lib[c1_id].name}-{self.cate_lib[c2_id].name}]，对吗？"
            if self.is_vague_enable:
                prompt += "(Y/N/U) U=暂存"
            else:
                prompt += "(Y/N)"
            print(prompt)
            ans = input().strip()
            
            if ans in ('Y', 'y'):
                self.add_pattern(c1_id, c2_id, w1_id, w2_id, False)
                print(f"✅ 已添加精准模式：{self.cate_lib[c1_id].name}-{self.cate_lib[c2_id].name}")
            elif self.is_vague_enable and ans in ('U', 'u'):
                self.add_pattern(c1_id, c2_id, w1_id, w2_id, True)
                print(f"✅ 已暂存模糊模式：{self.cate_lib[c1_id].name}-{self.cate_lib[c2_id].name}")
            else:
                print("❌ 已拒绝该模式，不记录！")
                return
        else:
            self.pattern_lib[p_id].match_rate = min(1.0, self.pattern_lib[p_id].match_rate + MATCH_UP)
            print(f"✅ 已强化模式：{self.cate_lib[c1_id].name}-{self.cate_lib[c2_id].name} 匹配率↑")

        for i in range(MAX_WORDS):
            if self.word_lib[i].is_used and self.word_lib[i].name != word1 and self.word_lib[i].name != word2:
                self.word_lib[i].weight = max(0.0, self.word_lib[i].weight - WEIGHT_DOWN)
                if self.word_lib[i].weight <= 0.0:
                    self.word_lib[i].is_used = False
                    self.cur_word_num -= 1

        print("------------------------ 本次语料学习完成 ------------------------\n")

    def switch_mode(self, mode: int) -> None:
        if mode not in (0, 1):
            print("❌ 模式错误！仅支持0（学习模式）、1（对话模式）")
            return
        self.cur_mode = mode
        mode_name = "学习模式" if mode == 0 else "对话模式"
        print(f"✅ 已成功切换至：{mode_name}\n")

    def switch_vague_mode(self, enable: bool) -> None:
        self.is_vague_enable = enable
        status = "开启" if enable else "关闭"
        options = "Y/N/U" if enable else "Y/N"
        print(f"✅ 模糊认知暂存功能已{status}，发问选项：{options}\n")

    def print_cognition(self) -> None:
        print("==================== 程序当前认知成果 ====================")
        print("【词库】（词名-特征-权重-模糊标记）：")
        for i in range(MAX_WORDS):
            if self.word_lib[i].is_used and self.word_lib[i].weight > 0.0:
                feats = "|".join(self.word_lib[i].features[:self.word_lib[i].feature_num])
                vague_str = "是" if self.word_lib[i].is_vague else "否"
                print(f"  {self.word_lib[i].name} - {feats} 权重：{self.word_lib[i].weight} | 模糊：{vague_str}")
        
        print("\n【分类库】（分类名-核心特征-包含词数）：")
        for i in range(MAX_CATES):
            if self.cate_lib[i].is_used:
                print(f"  {self.cate_lib[i].name} - 核心特征：{self.cate_lib[i].core_feat} | 词数：{self.cate_lib[i].word_num}")
        
        print("\n【模式库】（分类组合-匹配率-模糊标记）：")
        for i in range(MAX_PATTERNS):
            if self.pattern_lib[i].is_used and self.pattern_lib[i].match_rate > 0.0:
                vague_str = "是" if self.pattern_lib[i].is_vague else "否"
                print(f"  {self.pattern_lib[i].cate_comb} - 匹配率：{self.pattern_lib[i].match_rate} | 模糊：{vague_str}")
        
        print("==========================================================\n")

    def chat(self, input_text: str) -> None:
        if self.cur_mode != 1:
            print("❌ 当前为学习模式，请切换至对话模式后再对话！\n")
            return
        
        print(f"【用户】：{input_text}")
        core_word1, core_word2, feat1, feat2 = "", "", "", ""
        is_new_word = False

        if "吃" in input_text:
            core_word1 = "吃"
            feat1 = "动作"
            if "苹果" in input_text:
                core_word2 = "苹果"
                feat2 = "可吃"
            elif "香蕉" in input_text:
                core_word2 = "香蕉"
                feat2 = "可吃"
            elif "梨" in input_text:
                core_word2 = "梨"
                is_new_word = True
            elif "西瓜" in input_text:
                core_word2 = "西瓜"
                is_new_word = True
        elif "喝" in input_text:
            core_word1 = "喝"
            feat1 = "动作"
            if "水" in input_text:
                core_word2 = "水"
                feat2 = "可喝"
            elif "奶" in input_text:
                core_word2 = "奶"
                is_new_word = True
        elif "跑" in input_text:
            core_word1 = "跑"
            feat1 = "动作"
            if "小狗" in input_text:
                core_word2 = "小狗"
                feat2 = "会动"
            elif "小猫" in input_text:
                core_word2 = "小猫"
                feat2 = "会动"
            elif "小兔" in input_text:
                core_word2 = "小兔"
                is_new_word = True
        else:
            print("【程序】：我还没学过这个内容呢，快去学习模式教教我吧～")
            print("--------------------------------------------------------\n")
            return

        if is_new_word and core_word2:
            print(f"【程序】：我还不认识[{core_word2}]，它的特征是什么呀？（如可吃/会动/可喝）")
            feat2 = input().strip()
            print(f"【程序】：谢谢～我记住啦！{core_word2}-{feat2}")

        if core_word1 and core_word2 and feat1 and feat2:
            print(f"【对话语料自动学习】：{core_word1}({feat1})-{core_word2}({feat2})")
            self.process_corpus(core_word1, feat1, core_word2, feat2)

        resp = ""
        w1_id = self.find_word(core_word1)
        if w1_id != -1 and not self.word_lib[w1_id].is_vague and self.word_lib[w1_id].weight > WEIGHT_THRESHOLD:
            core_feat = self.word_lib[w1_id].features[0]
            c1_id = self.find_cate_by_feat(core_feat)
            if c1_id != -1:
                for i in range(MAX_PATTERNS):
                    if self.pattern_lib[i].is_used and not self.pattern_lib[i].is_vague and self.pattern_lib[i].match_rate > 0.0:
                        if self.cate_lib[c1_id].name in self.pattern_lib[i].cate_comb:
                            w2 = self.pattern_lib[i].word_id2 if self.word_lib[self.pattern_lib[i].word_id1].name == core_word1 else self.pattern_lib[i].word_id1
                            if self.word_lib[w2].is_used and not self.word_lib[w2].is_vague and self.word_lib[w2].weight > WEIGHT_THRESHOLD:
                                resp += self.word_lib[w2].name + "、"

        if not resp:
            print(f"【程序】：我还不知道{core_word1}可以和什么搭配呢～")
        else:
            resp = resp[:-1]
            print(f"【程序】：{core_word1}可以搭配：{resp}")
        
        print("--------------------------------------------------------\n")


def main():
    print("==================== 婴儿式认知成长程序 V1.0 (Python版) ====================")
    print("✅ 程序启动成功，默认模式：学习模式 | 模糊暂存：关闭 | 发问选项：Y/N")
    print("==========================================================================\n")

    baby = CognitionBaby()

    print("------------------------ 阶段1：婴儿级语料喂入 ------------------------")
    baby.process_corpus("吃", "动作", "苹果", "可吃")
    baby.process_corpus("喝", "动作", "水", "可喝")
    baby.print_cognition()

    print("------------------------ 阶段2：开启暂存开关，精细喂料 ------------------------")
    baby.switch_vague_mode(True)
    baby.process_corpus("吃", "动作", "榴莲", "可吃")
    baby.print_cognition()

    print("------------------------ 阶段3：对话模式，边聊边学 ------------------------")
    baby.switch_mode(1)
    baby.chat("吃什么？")
    baby.chat("吃梨")

    print("------------------------ 阶段4：切回学习模式，拓展语料 ------------------------")
    baby.switch_mode(0)
    baby.process_corpus("跑", "动作", "小狗", "会动")
    baby.print_cognition()

    print("✅ 程序运行结束！")


if __name__ == "__main__":
    main()
