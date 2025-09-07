'''
对文档的处理要考虑以下几点：
1. 文档类型
3. 文档结构- 结构化识别chunk边界
4. 文档特殊格式如代码 图表等
5. 文档内容关联度的关系建立 如parent-child关系 图谱建立依赖关系 索引建立这些关系 

1. 文档类型
按文档类型进行不同的size设置 # 需多加个文档类型判断的过程 
技术文档:chunk size=500-800 tokens，overlap=10-15%
新闻文章:chunk size=300-500 tokens，overlap=15-20%
法律文书:chunk size=600-1000 tokens，overlap=20-25%(法律条文关联性强)

2. 文档结构
参考以下伪代码代码逻辑
'''
# 分隔符的顺序和优先级比较重要
separators = [
    "\n\n", # 段落边界 - 自然
    "。\n", # 中文句子 - 换行
    ".\n", # 英文句子 -换行
    "。", # 中英文句号
    ".",
    "；", # 中文分号
    ";", # 英文分号
    "，", # 中文逗号
    ",", # 英文逗号
]

# 分隔符 按实践经验的优先级排序 再往后具体的处理可以灵活根据文档特点调整

# 基于此的文档结构切分方案
def struct_aware_chunk(text, base_size=500, max_size=1000):
    chunks = []
    separators = [
    "\n\n", # 段落边界 - 自然
    "。\n", # 中文句子 - 换行
    ".\n", # 英文句子 -换行
    "。", # 中英文句号
    ".",
    "；", # 中文分号
    ";", # 英文分号
    "，", # 中文逗号
    ",", # 英文逗号
    ]
    # 分隔符 按实践经验的优先级排序 再往后具体的处理可以灵活根据文档特点调整

    current_chunk = ""

    for separator in separators:
        if separator in text:
            parts = text.split(separator)
            for part in parts:
                if len(current_chunk) + len(part) <= max_size:
                    current_chunk += part + separator
                else:
                    if current_chunk:
                        chunks.append(current_chunk)
                    current_chunk = part
            break
    return chunks

'''
3. 文档特殊格式如代码 图表等

特殊文段的特别处理
3.1 代码段文段处理
需要注意
1.代码不能随便切断
2.注程和代码要保持关联
3.缩进很車要(Python、YAML)
可以参考的处理的伪代码
'''

def chunk code docunent(text):
    #先识别代码块
    code_pattern =r'```[\s\S]*?```'
    code blocks re.findall(code_pattern, text)

    #保护代码块不被切分
    for i,block in enumerate(code blocks):
        placeholder =f"__CODE_BLOCK_{i}__"
        text = text.replace(block,placeholder)

    #对剩余文本进行常规切分
    chunks=regular_chunk(text)
    # 还原代码块
    for i, block in enumerate(code blocks):
        placeholder=f"__CODE_BLOCK_{i}__"
        chunks = [c.replace(placeholder,block)for c in chunks]


    #检查chunk大小，超大的代码块单独处理
    finel_chunks =[]
    for chunk in chunks:
        if len(chunk)> MAX_CHUNK_SIZE:
            #这里可能需要切分超大代码决，但要保持语法完整性
            final_chunks.extend(split_large_code(chunk))
        else:
            final_chunks.append(chunk)
    return finel chunks

'''
3.2 表格处理
简单表格(<5列，<20行)→转Markdown
规则1 - 分类处理表格：
复杂表格 → 生成表格摘要 + 原始数据链接
关键数据表 → 存储为独立文档，建立引用关系
规则2 - 表格通用处理方式 
表格作为独立chunk 存储 不进行embedding 和周围的chunk关联 形成窗口或parent-child关系，用于检索返回

3.3 图片处理
图片作为独立chunk 存储 不进行embedding 和周围的chunk关联 形成窗口或parent-child关系，用于检索返回

parent-child关系建立可参考以下伪代码代码逻辑
'''
# 借鉴自 微软的GraphRAG的 Parent-Child 索引方案
# 大块的Parent chunks 保持完整上下文 用于返回
# 小块的Child chunks 用于检索 提高检索精度

class HierarchicalChunker:
    def create_chunks(self, doc):
        # 大块 保持完整性
        parent_chunks = self.create_parent_chunks(doc. size=1500)

        # 小块 用于检索 提高检索精度
        child_chunks = []

        for parent in parent_chunks:
            children = self.create_child_chunks(parent.content, size=300)
            for child in children:
                child.parent_id = parent.id
                child_chunks.append(child)

        return parent_chunks, child_chunks
    
    def retrieve(self,query,k=5):
        # 先用child chunks 检索(精度高)
        relevant_children = self.retrieve_child_chunks(query,k=k*2)

        # 然后结合parent chunks 返回 上下文完整
        parent_ids = set(child.parent_id for child in relevant_children)

        return [self.get_parent(pid) for pid in parent_ids][:k]



# 将其延申应用到图表  - 图表作为parent chunks 信息 仅返回 不检索 避免 针对图表理解的复杂设计

'''
文档内容关联度的关系建立 如parent-child关系 图谱建立依赖关系 索引建立这些关系 
parent-child关系建立可参考之前的代码 针对文本相互之间的parent-child关系建立 针对图表的parent-child关系建立 都要做
其他的依赖关系可以选择性去做 根据实际情况来 （在初版时先做一些通用的处理）
'''

'''
一些好用的其他可以参考的工具以及库如下伪代码
'''

# 文档预处理与分类
# 伪代码参考以下：
class DocumentProcessor:
    def init (self):
        #根据文档类型选择后续的处理方式
        self.strategies = {
            'code':self.process_code,
            'markdown': self.process_markdown,
            'pdf': self.process_pdf,
            'general': self.process_general
        }

    def process(self, doc):
        doc_type = self.detect_type(doc)#这里有个细节:先采样分析
        sample=doc[:5000]#只分析前5000字符
        
        if '```' in sample and sample.count('```')>2:
            doc_type ='code'
        elif sample.count('#')>5:
            doc_type ='markdown'
        return self.strategies[doc_type](doc)


# 用unstructured处理复杂pdf word ppt这些文档 主要是使用fast模式 快速处理
# Unstructured 针对复杂文档进行处理
from unstructured.partition.pdf import partition_pdf

elements = partition_pdf("/home/yy/agentic_rag/multimodal-rag-assemblyai/data/long.pdf",
                        strategy="fast", # hi_res比较慢 先用fast过
                        infer_table_structure=True,
                        include_page_breaks=True)

for element in elements:
    if element.category == "Table":
        # 表格单独处理
        process_table(element)
    elif element.category == "Title":
        # 标题可以作为chunk边界
        mark_boundary(element)




# 索引构建可以用llama_index 的SentenceSplitter 和 SentenceWindowNodeParser 
from llama_index.core.node_parser import SentenceSplitter

# 句子级别的切分用这个效果还可以
parser = SentenceSplitter(
    chunk_size=512,
    chunk_overlap=20,
    paragraph_separator="\n\n",
    secondary_chunk_regex="[^,.；。？！]+[,.；。？！]?"
)

# 长文档则推荐使用SentenceWindowNodeParser