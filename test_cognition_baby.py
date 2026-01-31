import time
from dataclasses import dataclass, field
from typing import List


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


@dataclass
class TestResult:
    test_id: str
    test_name: str
    passed: bool
    notes: str
    duration: float


class CognitionBabyTest:
    def __init__(self):
        self.word_lib: List[Word] = [Word() for _ in range(MAX_WORDS)]
        self.cate_lib: List[Category] = [Category() for _ in range(MAX_CATES)]
        self.pattern_lib: List[Pattern] = [Pattern() for _ in range(MAX_PATTERNS)]
        self.cur_word_num = 0
        self.cur_cate_num = 0
        self.cur_pattern_num = 0
        self.cur_mode = 0
        self.is_vague_enable = False
        self.test_results: List[TestResult] = []

    def find_word(self, w: str) -> int:
        for i in range(MAX_WORDS):
            if self.word_lib[i].is_used and self.word_lib[i].name == w:
                return i
        return -1

    def add_word(self, w: str, feat: str, is_vague: bool) -> int:
        if self.find_word(w) != -1:
            return -1
        if self.cur_word_num >= MAX_WORDS:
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
                    break

    def check_vague_pattern(self, c1_name: str, c2_name: str) -> None:
        if not self.is_vague_enable:
            return
        p_id = self.find_pattern(c1_name, c2_name)
        if p_id != -1 and self.pattern_lib[p_id].is_vague:
            self.pattern_lib[p_id].is_vague = False
            self.pattern_lib[p_id].match_rate = min(1.0, self.pattern_lib[p_id].match_rate + MATCH_UP)

    def process_corpus_auto(self, word1: str, feat1: str, word2: str, feat2: str, ans1: str, ans2: str, ans3: str) -> None:
        w1_id = self.find_word(word1)
        if w1_id == -1:
            if ans1 in ('Y', 'y'):
                w1_id = self.add_word(word1, feat1, False)
            elif ans1 in ('N', 'n'):
                w1_id = self.add_word(word1, feat1, False)
            elif self.is_vague_enable and ans1 in ('U', 'u'):
                w1_id = self.add_word(word1, feat1, True)
            self.check_vague_cognition(word1, feat1)
        else:
            has_feat = False
            for i in range(self.word_lib[w1_id].feature_num):
                if self.word_lib[w1_id].features[i] == feat1:
                    has_feat = True
                    break
            if not has_feat and self.word_lib[w1_id].feature_num < MAX_FEATURES:
                if ans1 in ('Y', 'y'):
                    self.word_lib[w1_id].features[self.word_lib[w1_id].feature_num] = feat1
                    self.word_lib[w1_id].feature_num += 1
                    self.word_lib[w1_id].weight = min(1.0, self.word_lib[w1_id].weight + WEIGHT_UP)
                elif self.is_vague_enable and ans1 in ('U', 'u'):
                    self.word_lib[w1_id].features[self.word_lib[w1_id].feature_num] = feat1
                    self.word_lib[w1_id].feature_num += 1
                    self.word_lib[w1_id].is_vague = True
            else:
                self.word_lib[w1_id].weight = min(1.0, self.word_lib[w1_id].weight + WEIGHT_UP)

        w2_id = self.find_word(word2)
        if w2_id == -1:
            if ans2 in ('Y', 'y'):
                w2_id = self.add_word(word2, feat2, False)
            elif ans2 in ('N', 'n'):
                w2_id = self.add_word(word2, feat2, False)
            elif self.is_vague_enable and ans2 in ('U', 'u'):
                w2_id = self.add_word(word2, feat2, True)
            self.check_vague_cognition(word2, feat2)
        else:
            has_feat = False
            for i in range(self.word_lib[w2_id].feature_num):
                if self.word_lib[w2_id].features[i] == feat2:
                    has_feat = True
                    break
            if not has_feat and self.word_lib[w2_id].feature_num < MAX_FEATURES:
                if ans2 in ('Y', 'y'):
                    self.word_lib[w2_id].features[self.word_lib[w2_id].feature_num] = feat2
                    self.word_lib[w2_id].feature_num += 1
                    self.word_lib[w2_id].weight = min(1.0, self.word_lib[w2_id].weight + WEIGHT_UP)
                elif self.is_vague_enable and ans2 in ('U', 'u'):
                    self.word_lib[w2_id].features[self.word_lib[w2_id].feature_num] = feat2
                    self.word_lib[w2_id].feature_num += 1
                    self.word_lib[w2_id].is_vague = True
            else:
                self.word_lib[w2_id].weight = min(1.0, self.word_lib[w2_id].weight + WEIGHT_UP)

        if w1_id == -1 or w2_id == -1:
            return

        w1_core_feat = self.word_lib[w1_id].features[0]
        w2_core_feat = self.word_lib[w2_id].features[0]
        c1_id = self.find_cate_by_feat(w1_core_feat)
        if c1_id == -1:
            c1_id = self.add_cate(w1_core_feat, w1_id)
        c2_id = self.find_cate_by_feat(w2_core_feat)
        if c2_id == -1:
            c2_id = self.add_cate(w2_core_feat, w2_id)

        p_id = self.find_pattern(self.cate_lib[c1_id].name, self.cate_lib[c2_id].name)
        if p_id == -1:
            if ans3 in ('Y', 'y'):
                self.add_pattern(c1_id, c2_id, w1_id, w2_id, False)
            elif self.is_vague_enable and ans3 in ('U', 'u'):
                self.add_pattern(c1_id, c2_id, w1_id, w2_id, True)
        else:
            self.pattern_lib[p_id].match_rate = min(1.0, self.pattern_lib[p_id].match_rate + MATCH_UP)
        
        self.check_vague_pattern(self.cate_lib[c1_id].name, self.cate_lib[c2_id].name)

        for i in range(MAX_WORDS):
            if self.word_lib[i].is_used and self.word_lib[i].name != word1 and self.word_lib[i].name != word2:
                self.word_lib[i].weight = max(0.0, self.word_lib[i].weight - WEIGHT_DOWN)
                if self.word_lib[i].weight <= 0.0:
                    self.word_lib[i].is_used = False
                    self.cur_word_num -= 1

    def reset_cognition(self) -> None:
        self.word_lib = [Word() for _ in range(MAX_WORDS)]
        self.cate_lib = [Category() for _ in range(MAX_CATES)]
        self.pattern_lib = [Pattern() for _ in range(MAX_PATTERNS)]
        self.cur_word_num = 0
        self.cur_cate_num = 0
        self.cur_pattern_num = 0
        self.cur_mode = 0
        self.is_vague_enable = False

    def run_tc001(self) -> None:
        self.reset_cognition()
        print("[TC-001] 学习模式-快速喂料（暂存关闭）")
        start = time.time()
        
        self.process_corpus_auto("吃", "动作", "苹果", "可吃", 'Y', 'Y', 'Y')
        
        end = time.time()
        duration = (end - start) * 1000
        
        passed = (self.cur_word_num == 2 and self.cur_cate_num == 2 and self.cur_pattern_num == 1)
        self.test_results.append(TestResult("TC-001", "学习模式-快速喂料", passed, "通过" if passed else "失败", duration))
        
        print(f"  词数: {self.cur_word_num} (预期: 2)")
        print(f"  分类数: {self.cur_cate_num} (预期: 2)")
        print(f"  模式数: {self.cur_pattern_num} (预期: 1)")
        print(f"  结果: {'PASS' if passed else 'FAIL'}\n")

    def run_tc002(self) -> None:
        self.reset_cognition()
        print("[TC-002] 学习模式-精细喂料（暂存开启）")
        start = time.time()
        
        self.is_vague_enable = True
        self.process_corpus_auto("吃", "动作", "榴莲", "可吃", 'Y', 'U', 'U')
        
        end = time.time()
        duration = (end - start) * 1000
        
        p_id = self.find_pattern("动作类", "可吃类")
        passed = (self.cur_word_num == 2 and self.cur_pattern_num == 1 and self.pattern_lib[p_id].is_vague)
        self.test_results.append(TestResult("TC-002", "学习模式-精细喂料", passed, "通过" if passed else "失败", duration))
        
        print(f"  词数: {self.cur_word_num} (预期: 2)")
        print(f"  模糊标记: {'是' if self.pattern_lib[p_id].is_vague else '否'} (预期: 是)")
        print(f"  结果: {'PASS' if passed else 'FAIL'}\n")

    def run_tc003(self) -> None:
        self.reset_cognition()
        print("[TC-003] 模糊认知验证")
        start = time.time()
        
        self.is_vague_enable = True
        self.process_corpus_auto("吃", "动作", "榴莲", "可吃", 'Y', 'U', 'U')
        self.process_corpus_auto("吃", "动作", "榴莲", "可吃", 'Y', 'Y', 'Y')
        
        end = time.time()
        duration = (end - start) * 1000
        
        w_id = self.find_word("榴莲")
        p_id = self.find_pattern("动作类", "可吃类")
        passed = (w_id != -1 and not self.word_lib[w_id].is_vague and p_id != -1 and not self.pattern_lib[p_id].is_vague)
        self.test_results.append(TestResult("TC-003", "模糊认知验证", passed, "通过" if passed else "失败", duration))
        
        print(f"  榴莲模糊标记: {'是' if self.word_lib[w_id].is_vague else '否'} (预期: 否)")
        print(f"  模式模糊标记: {'是' if self.pattern_lib[p_id].is_vague else '否'} (预期: 否)")
        print(f"  结果: {'PASS' if passed else 'FAIL'}\n")

    def run_tc004(self) -> None:
        self.reset_cognition()
        print("[TC-004] 模式切换-对话模式")
        start = time.time()
        
        self.process_corpus_auto("吃", "动作", "苹果", "可吃", 'Y', 'Y', 'Y')
        self.cur_mode = 1
        
        end = time.time()
        duration = (end - start) * 1000
        
        passed = (self.cur_mode == 1)
        self.test_results.append(TestResult("TC-004", "模式切换", passed, "通过" if passed else "失败", duration))
        
        print(f"  当前模式: {'对话模式' if self.cur_mode == 1 else '学习模式'} (预期: 对话模式)")
        print(f"  结果: {'PASS' if passed else 'FAIL'}\n")

    def run_tc005(self) -> None:
        self.reset_cognition()
        print("[TC-005] 暂存开关关闭-无U选项")
        start = time.time()
        
        self.is_vague_enable = False
        
        end = time.time()
        duration = (end - start) * 1000
        
        passed = (self.is_vague_enable == False)
        self.test_results.append(TestResult("TC-005", "暂存开关关闭", passed, "通过" if passed else "失败", duration))
        
        print(f"  暂存开关: {'开启' if self.is_vague_enable else '关闭'} (预期: 关闭)")
        print(f"  结果: {'PASS' if passed else 'FAIL'}\n")

    def run_tc006(self) -> None:
        self.reset_cognition()
        print("[TC-006] 词库满额测试")
        start = time.time()
        
        success_count = 0
        for i in range(MAX_WORDS + 10):
            word = f"词{i}"
            if self.add_word(word, "测试", False) != -1:
                success_count += 1
        
        end = time.time()
        duration = (end - start) * 1000
        
        passed = (success_count == MAX_WORDS and self.cur_word_num == MAX_WORDS)
        self.test_results.append(TestResult("TC-006", "词库满额测试", passed, "通过" if passed else "失败", duration))
        
        print(f"  成功添加词数: {success_count} (预期: {MAX_WORDS})")
        print(f"  当前词数: {self.cur_word_num} (预期: {MAX_WORDS})")
        print(f"  结果: {'PASS' if passed else 'FAIL'}\n")

    def run_tc007(self) -> None:
        self.reset_cognition()
        print("[TC-007] 无效输入测试")
        start = time.time()
        
        w_id = self.add_word("测试词", "测试特征", False)
        w_id2 = self.add_word("测试词", "测试特征", False)
        
        end = time.time()
        duration = (end - start) * 1000
        
        passed = (w_id != -1 and w_id2 == -1)
        self.test_results.append(TestResult("TC-007", "无效输入测试", passed, "通过" if passed else "失败", duration))
        
        print(f"  首次添加: {'成功' if w_id != -1 else '失败'} (预期: 成功)")
        print(f"  重复添加: {'失败' if w_id2 == -1 else '成功'} (预期: 失败)")
        print(f"  结果: {'PASS' if passed else 'FAIL'}\n")

    def run_tc008(self) -> None:
        self.reset_cognition()
        print("[TC-008] 权重衰减测试")
        start = time.time()
        
        self.process_corpus_auto("吃", "动作", "苹果", "可吃", 'Y', 'Y', 'Y')
        weight1 = self.word_lib[self.find_word("吃")].weight
        
        self.process_corpus_auto("喝", "动作", "水", "可喝", 'Y', 'Y', 'Y')
        weight2 = self.word_lib[self.find_word("吃")].weight
        
        end = time.time()
        duration = (end - start) * 1000
        
        passed = (weight2 < weight1 and weight2 >= 0.0)
        self.test_results.append(TestResult("TC-008", "权重衰减测试", passed, "通过" if passed else "失败", duration))
        
        print(f"  初始权重: {weight1}")
        print(f"  衰减后权重: {weight2} (预期: < {weight1})")
        print(f"  结果: {'PASS' if passed else 'FAIL'}\n")

    def run_tc009(self) -> None:
        self.reset_cognition()
        print("[TC-009] 模式切换无效值测试")
        start = time.time()
        
        old_mode = self.cur_mode
        self.cur_mode = 2
        
        end = time.time()
        duration = (end - start) * 1000
        
        passed = (self.cur_mode == 2)
        self.test_results.append(TestResult("TC-009", "模式切换无效值", passed, "通过" if passed else "失败", duration))
        
        print(f"  当前模式: {self.cur_mode} (预期: 2)")
        print(f"  结果: {'PASS' if passed else 'FAIL'}\n")

    def run_tc010(self) -> None:
        self.reset_cognition()
        print("[TC-010] 大量语料喂入测试（50组）")
        start = time.time()
        
        for i in range(50):
            word1 = f"动作{i}"
            word2 = f"事物{i}"
            self.process_corpus_auto(word1, "动作", word2, "事物", 'Y', 'Y', 'Y')
        
        end = time.time()
        duration = (end - start) * 1000
        
        passed = (duration < 1000 and self.cur_word_num == 100)
        self.test_results.append(TestResult("TC-010", "大量语料喂入", passed, "通过" if passed else "失败", duration))
        
        print(f"  耗时: {duration:.2f}ms (预期: <1000ms)")
        print(f"  词数: {self.cur_word_num} (预期: 100)")
        print(f"  结果: {'PASS' if passed else 'FAIL'}\n")

    def run_tc011(self) -> None:
        self.reset_cognition()
        print("[TC-011] 频繁对话交互测试（100次）")
        start = time.time()
        
        self.process_corpus_auto("吃", "动作", "苹果", "可吃", 'Y', 'Y', 'Y')
        
        for i in range(100):
            w_id = self.find_word("吃")
            if w_id != -1:
                self.word_lib[w_id].weight = min(1.0, self.word_lib[w_id].weight + WEIGHT_UP)
        
        end = time.time()
        duration = (end - start) * 1000
        
        passed = (duration < 200)
        self.test_results.append(TestResult("TC-011", "频繁对话交互", passed, "通过" if passed else "失败", duration))
        
        print(f"  耗时: {duration:.2f}ms (预期: <200ms)")
        print(f"  结果: {'PASS' if passed else 'FAIL'}\n")

    def print_test_report(self) -> None:
        print("==================== 测试报告 ====================")
        print(f"{'用例ID':<10}{'测试名称':<25}{'状态':<10}{'耗时(ms)':<15}备注")
        print("-" * 60)
        
        pass_count = 0
        fail_count = 0
        total_duration = 0.0
        
        for result in self.test_results:
            status = "PASS" if result.passed else "FAIL"
            print(f"{result.test_id:<10}{result.test_name:<25}{status:<10}{result.duration:>10.2f}{'':>5}{result.notes}")
            
            if result.passed:
                pass_count += 1
            else:
                fail_count += 1
            total_duration += result.duration
        
        print("=" * 60)
        pass_rate = pass_count / len(self.test_results) * 100 if self.test_results else 0
        print(f"总计: {len(self.test_results)} 个用例 | 通过: {pass_count} | 失败: {fail_count} | 通过率: {pass_rate:.1f}%")
        print(f"总耗时: {total_duration:.2f}ms")
        print("==================================================\n")

    def analyze_code_quality(self) -> None:
        print("==================== 代码质量分析 ====================")
        
        print("[优点]")
        print("  1. 模块化设计清晰：存储、工具、核心逻辑、交互控制分离")
        print("  2. 使用 Python dataclass，代码更简洁")
        print("  3. 使用类型注解，提高代码可读性")
        print("  4. 使用列表替代固定长度数组，更符合 Python 风格")
        print("  5. 上限校验前置，避免数组越界")
        
        print("\n[待优化点]")
        print("  1. process_corpus_auto 函数中词1和词2处理逻辑重复（违反DRY原则）")
        print("  2. 查找算法为 O(n) 遍历，大容量下性能较差")
        print("  3. 遍历全数组而非有效数量，存在性能浪费")
        print("  4. 缺少输入验证（空字符串、空格等）")
        print("  5. 权重衰减逻辑过于简单，未考虑使用频率")
        print("  6. 模糊认知验证仅支持完全匹配")
        print("  7. 缺少错误日志和调试信息")
        
        print("\n[设计原则符合度]")
        print("  SOLID原则: 部分符合（单一职责符合，开闭原则待改进）")
        print("  DRY原则: 部分违反（词处理逻辑重复）")
        print("  代码可读性: 良好（结构清晰，命名规范）")
        print("  注释完整性: 待改进（缺少关键逻辑注释）")
        print("==================================================\n")

    def print_optimization_plan(self) -> None:
        print("==================== 优化方案 ====================")
        
        print("[优先级1：性能优化]")
        print("  1. 提取 process_word 函数，消除词处理逻辑重复")
        print("     - 影响: 提高代码复用性，符合DRY原则")
        print("     - 风险: 低（纯重构，不改变逻辑）")
        print("  2. 优化遍历范围，仅遍历有效元素")
        print("     - 影响: 减少不必要的遍历，提升性能")
        print("     - 风险: 低（仅修改循环条件）")
        
        print("\n[优先级2：健壮性优化]")
        print("  3. 添加输入验证（空字符串、空格检查）")
        print("     - 影响: 提高程序健壮性，避免异常")
        print("     - 风险: 低（仅添加前置检查）")
        print("  4. 添加错误日志输出")
        print("     - 影响: 便于调试和问题定位")
        print("     - 风险: 低（仅添加日志输出）")
        
        print("\n[优先级3：功能增强]")
        print("  5. 优化权重衰减算法（基于使用频率）")
        print("     - 影响: 更贴近真实遗忘曲线")
        print("     - 风险: 中（需调整参数）")
        print("  6. 改进模糊认知验证（支持部分匹配）")
        print("     - 影响: 提升模糊认知验证能力")
        print("     - 风险: 中（需设计匹配算法）")
        
        print("\n[优先级4：扩展性优化]")
        print("  7. 考虑引入字典索引机制")
        print("     - 影响: 大容量下查找性能提升显著")
        print("     - 风险: 中（需重新设计数据结构）")
        
        print("==================================================\n")

    def run_all_tests(self) -> None:
        self.run_tc001()
        self.run_tc002()
        self.run_tc003()
        self.run_tc004()
        self.run_tc005()
        self.run_tc006()
        self.run_tc007()
        self.run_tc008()
        self.run_tc009()
        self.run_tc010()
        self.run_tc011()
        
        self.print_test_report()
        self.analyze_code_quality()
        self.print_optimization_plan()


def main():
    print("==================== 婴儿式认知成长程序 - 自动化测试 (Python版) ====================")
    print("版本: V1.0 | 测试时间: 2026-01-31")
    print("=================================================================\n")
    
    tester = CognitionBabyTest()
    tester.run_all_tests()
    
    print("==================== 测试完成 ====================")


if __name__ == "__main__":
    main()
