# 图表处理方式详解

## 📊 项目中的图表处理策略

该项目采用了多层次、多模态的图表处理方式，主要分为以下几个阶段：

### 1. 文档解析阶段

#### 主要工具：Unstructured + PyMuPDF

**处理流程：**
```
PDF文档 → Unstructured解析 → 元素分类 → 结构化提取
```

**具体实现：**

```python
# 使用Unstructured进行结构化解析
elements = partition_pdf(
    file_path,
    strategy="fast",  # 快速模式
    infer_table_structure=True,  # 推断表格结构
    include_page_breaks=True,    # 包含分页信息
    chunking_strategy="by_title", # 按标题分块
    max_characters=1500,         # 最大字符数
    combine_text_under_n_chars=100
)
```

### 2. 表格处理方式

#### 2.1 表格识别与提取

**处理步骤：**

1. **表格检测**：Unstructured自动识别PDF中的表格元素
2. **结构解析**：提取表格的HTML结构
3. **数据转换**：将HTML表格转换为结构化数据

**代码示例：**

```python
def _process_table_element(self, element, page_number: int) -> Optional[TableElement]:
    """处理表格元素"""
    try:
        table_data = []
        headers = []
        
        # 如果元素包含HTML表格结构
        if hasattr(element, 'metadata') and element.metadata.text_as_html:
            # 使用pandas解析HTML表格
            import pandas as pd
            from io import StringIO
            
            df = pd.read_html(StringIO(element.metadata.text_as_html))[0]
            table_data = df.values.tolist()  # 转换为列表格式
            headers = df.columns.tolist()    # 提取表头
        
        # 判断表格复杂度
        is_simple = (len(table_data) <= 20 and len(headers) <= 5)
        
        return TableElement(
            content=str(element),           # 原始文本内容
            content_type=ContentType.TABLE,
            page_number=page_number,
            table_data=table_data,          # 结构化数据
            headers=headers,                # 表头信息
            rows=len(table_data),           # 行数
            cols=len(headers),              # 列数
            is_simple=is_simple,            # 复杂度标记
            metadata={"source": "unstructured"}
        )
    except Exception as e:
        logger.error(f"Error processing table element: {e}")
        return None
```

#### 2.2 表格分类策略

**简单表格（≤20行，≤5列）：**
- 直接转换为Markdown格式
- 完整存储表格数据
- 用于直接检索和展示

**复杂表格（>20行或>5列）：**
- 生成表格摘要
- 存储关键数据点
- 建立引用关系

#### 2.3 表格嵌入策略

```python
def get_multimodal_embedding(self, chunk: DocumentChunk) -> List[float]:
    """为表格生成嵌入"""
    if chunk.content_type == ContentType.TABLE:
        # 增强表格文本描述
        enhanced_text = f"Table data: {chunk.content}"
        if chunk.metadata.get('headers'):
            enhanced_text += f" Headers: {', '.join(chunk.metadata['headers'])}"
        return self.get_text_embedding(enhanced_text)
```

### 3. 图片处理方式

#### 3.1 图片识别与提取

**主要方法：**

1. **Unstructured方式**（首选）：
   - 自动识别PDF中的图片元素
   - 提取图片元数据
   - 获取图片路径信息

2. **PyMuPDF方式**（备用）：
   - 逐页扫描图片
   - 提取图片像素数据
   - 保存为PNG格式

**代码示例：**

```python
def _process_image_element(self, element, page_number: int, file_path: str) -> Optional[ImageElement]:
    """处理图片元素（Unstructured方式）"""
    try:
        image_path = None
        if hasattr(element, 'metadata') and element.metadata.image_path:
            image_path = element.metadata.image_path
        
        return ImageElement(
            content=str(element),           # 图片描述文本
            content_type=ContentType.IMAGE,
            page_number=page_number,
            image_path=image_path,          # 图片文件路径
            metadata={"source": "unstructured"}
        )
    except Exception as e:
        logger.error(f"Error processing image element: {e}")
        return None

def _fallback_pdf_processing(self, file_path: str) -> List[DocumentElement]:
    """备用图片处理（PyMuPDF方式）"""
    try:
        doc = fitz.open(file_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # 提取页面中的图片
            image_list = page.get_images()
            for img_index, img in enumerate(image_list):
                try:
                    xref = img[0]
                    pix = fitz.Pixmap(doc, xref)
                    
                    # 只处理RGB或灰度图片
                    if pix.n - pix.alpha < 4:
                        # 保存图片到输出目录
                        image_path = f"{config.OUTPUT_DIR}/images/page_{page_num+1}_img_{img_index}.png"
                        os.makedirs(os.path.dirname(image_path), exist_ok=True)
                        pix.save(image_path)
                        
                        image_element = ImageElement(
                            content=f"Image on page {page_num + 1}",
                            content_type=ContentType.IMAGE,
                            page_number=page_num + 1,
                            image_path=image_path,
                            width=pix.width,
                            height=pix.height,
                            format="png",
                            metadata={"source": "pymupdf"}
                        )
                        document_elements.append(image_element)
                    
                    pix = None
                except Exception as e:
                    logger.error(f"Error extracting image: {e}")
                    continue
    except Exception as e:
        logger.error(f"Error in fallback PDF processing: {e}")
        return []
```

#### 3.2 图片嵌入策略

**本地化处理方式：**

```python
def get_image_embedding(self, image_path: str) -> List[float]:
    """为图片生成嵌入（本地化方式）"""
    try:
        # 1. 调整图片大小以优化处理
        resized_path = self.resize_image(image_path)
        
        # 2. 基于文件名和基本信息创建描述
        filename = os.path.basename(image_path)
        description = f"Image: {filename}"
        
        # 3. 使用BGE-M3模型生成文本嵌入
        return self.get_text_embedding(description)
        
    except Exception as e:
        logger.error(f"Error getting image embedding: {e}")
        # 备用方案：使用文件名生成嵌入
        return self.get_text_embedding(f"Image: {os.path.basename(image_path)}")

def resize_image(self, image_path: str, max_size: tuple = (1024, 1024)) -> str:
    """调整图片大小"""
    try:
        with Image.open(image_path) as img:
            # 转换为RGB格式
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # 保持宽高比调整大小
            img.thumbnail(max_size, Image.Resampling.LANCZOS)
            
            # 保存调整后的图片
            resized_path = image_path.replace('.', '_resized.')
            img.save(resized_path, 'JPEG', quality=85)
            
            return resized_path
    except Exception as e:
        logger.error(f"Error resizing image {image_path}: {e}")
        return image_path
```

### 4. 层次化分块策略

#### 4.1 Parent-Child关系建立

**表格处理：**
```python
def create_parent_chunks(self, elements: List[DocumentElement], document_type: DocumentType) -> List[DocumentChunk]:
    """创建父级块"""
    for element in elements:
        if element.content_type == ContentType.TABLE:
            # 表格作为独立的父级块
            if current_chunk_content.strip():
                # 保存当前文本块
                parent_chunk = self._create_chunk(...)
                parent_chunks.append(parent_chunk)
                current_chunk_content = ""
            
            # 创建表格块
            table_chunk = self._create_chunk(
                content=element.content,
                content_type=ContentType.TABLE,
                chunk_type=ChunkType.STANDALONE,  # 独立块
                page_number=element.page_number,
                source_file=element.metadata.get('source_file', ''),
                elements=[element]
            )
            parent_chunks.append(table_chunk)
```

**图片处理：**
```python
elif element.content_type == ContentType.IMAGE:
    # 图片作为独立的父级块
    if current_chunk_content.strip():
        parent_chunk = self._create_chunk(...)
        parent_chunks.append(parent_chunk)
        current_chunk_content = ""
    
    # 创建图片块
    image_chunk = self._create_chunk(
        content=element.content,
        content_type=ContentType.IMAGE,
        chunk_type=ChunkType.STANDALONE,  # 独立块
        page_number=element.page_number,
        source_file=element.metadata.get('source_file', ''),
        elements=[element]
    )
    parent_chunks.append(image_chunk)
```

### 5. 检索和响应策略

#### 5.1 多模态检索

```python
def search(self, query_embedding: List[float], limit: int = 5, 
           content_types: Optional[List[ContentType]] = None) -> List[SearchResult]:
    """多模态检索"""
    # 构建内容类型过滤器
    filter_expr = None
    if content_types:
        content_type_values = [ct.value for ct in content_types]
        filter_expr = f"content_type in {content_type_values}"
    
    # 执行向量搜索
    results = self.collection.query(
        query_embeddings=[query_embedding],
        n_results=limit,
        where=filter_expr,  # 可以过滤特定内容类型
        include=["documents", "metadatas", "distances"]
    )
```

#### 5.2 Agent协作处理

```python
def create_multimodal_crew(self, query: str) -> Crew:
    """创建多模态分析团队"""
    # 创建专门的表格分析Agent
    table_agent = self.agent_factory.create_table_analysis_agent()
    
    # 创建专门的图片分析Agent
    image_agent = self.agent_factory.create_image_analysis_agent()
    
    # 创建任务
    table_task = self.task_factory.create_table_analysis_task(query, table_agent)
    image_task = self.task_factory.create_image_analysis_task(query, image_agent)
    
    return Crew(
        agents=[research_agent, table_agent, image_agent, response_agent],
        tasks=[research_task, table_task, image_task, response_task],
        verbose=True,
        memory=True
    )
```

## 📋 处理流程总结

### 完整处理流程示例

假设有一个包含表格和图片的PDF文档：

1. **文档输入**：`financial_report.pdf`

2. **解析阶段**：
   ```
   PDF → Unstructured解析 → 识别出：
   - 文本段落：5个
   - 表格：2个（收入表、支出表）
   - 图片：3个（图表、流程图、照片）
   ```

3. **元素处理**：
   ```
   表格1（收入表）：
   - 检测：20行×4列
   - 分类：简单表格
   - 处理：完整提取数据
   - 嵌入：Table data: 收入表 Headers: 月份, 收入, 支出, 利润
   
   图片1（销售图表）：
   - 检测：PNG格式，1024×768
   - 处理：保存到outputs/images/
   - 嵌入：Image: page_3_img_0.png
   ```

4. **分块存储**：
   ```
   Parent Chunks:
   - 文本块1：1500字符（包含表格上下文）
   - 表格块1：独立存储（收入表数据）
   - 图片块1：独立存储（销售图表）
   
   Child Chunks:
   - 文本块1的子块：300字符×5个
   ```

5. **查询处理**：
   ```
   用户查询："去年的收入情况如何？"
   
   检索结果：
   - 表格块1：相关性0.85（收入表数据）
   - 文本块1：相关性0.72（相关描述）
   - 图片块1：相关性0.68（销售图表）
   
   Agent响应：
   - 表格Agent：分析收入数据，提取关键指标
   - 图片Agent：描述销售图表趋势
   - 响应Agent：综合生成完整回答
   ```

## 🎯 优势特点

1. **多模态融合**：文本、表格、图片统一处理
2. **结构保持**：保持原始文档的结构关系
3. **智能分类**：根据复杂度采用不同处理策略
4. **本地化处理**：无需外部API，完全本地运行
5. **层次化检索**：Parent-Child关系提高检索精度
6. **Agent协作**：专门的Agent处理不同类型内容

这种处理方式确保了复杂PDF文档中的图表信息能够被有效提取、存储和检索，为用户提供全面的文档分析能力。
