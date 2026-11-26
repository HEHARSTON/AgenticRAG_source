import os
import sys
import json
import glob
from typing import Optional, List, Dict, Union, Generator
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nekg_schema import ENTITY_TYPES, RELATIONS

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class ExtractionClient:
    """OpenAI-compatible client used for reproducible NEKG extraction."""

    def __init__(
        self,
        system: str,
        temperature: float = 0.2,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Set OPENAI_API_KEY before running NEKG extraction")
        base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.system = system
        self.temperature = temperature

    def chat(self, model: str, messages: Optional[List[Dict]] = None, stream: bool = False,
             max_retries: int = 3, retry_delay: int = 5, **kwargs) -> Union[str, Generator]:
        """增强的聊天对话功能，包含重试机制"""
        messages = list(messages or [])

        if messages and messages[0].get("role") != "system":
            messages = [{"role": "system", "content": self.system}, *messages]
        elif not messages:
            messages = [{"role": "system", "content": self.system}]

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=self.temperature,
                    stream=stream,
                    **kwargs,
                )
                if stream:
                    return response
                return (response.choices[0].message.content or "").strip()
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"最终聊天尝试失败: {str(e)}")
                    return None
                print(f"尝试 {attempt + 1} 失败: {str(e)}, {retry_delay}秒后重试...")
                time.sleep(retry_delay)


def is_valid_json(text: str) -> bool:
    """验证文本是否为有效的JSON格式"""
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False


def process_json_response(response: str) -> Optional[dict]:
    """处理响应文本，提取并验证JSON内容"""
    try:
        # 尝试直接解析为JSON
        if is_valid_json(response):
            return json.loads(response)

        # 如果响应包含```json标记，尝试提取
        if "```json" in response:
            json_text = response.split("```json")[1].split("```")[0].strip()
            if is_valid_json(json_text):
                return json.loads(json_text)
        
        if "```" in response:
            json_text = response.split("```")[1].split("```")[0].strip()
            if is_valid_json(json_text):
                return json.loads(json_text)

        # 尝试查找{开始的位置
        start_idx = response.find('[')
        end_idx = response.rfind(']')
        if start_idx != -1 and end_idx != -1:
            json_text = response[start_idx:end_idx + 1]
            if is_valid_json(json_text):
                return json.loads(json_text)

        # 如果返回结果是 [] 空数组，也视为有效
        if "[]" in response:
            return []

        print("无法从响应中提取有效的JSON")
        return None
    except Exception as e:
        print(f"处理JSON响应时出错: {str(e)}")
        return None


def build_extraction_prompt(text_content, subject="", chapter="", section="", heading=""):
    """Assemble subject, chapter, section, and heading cues around one passage."""
    lines = []
    if subject:
        lines.append(f"学科: {subject}")
    if chapter:
        lines.append(f"章节: {chapter}")
    if section:
        lines.append(f"小节: {section}")
    if heading:
        lines.append(f"标题: {heading}")
    context = "\n".join(lines)
    entity_list = "、".join(ENTITY_TYPES)
    relation_list = "、".join(RELATIONS)
    return f"""{context}

请按系统规则从以下护理专业文本中抽取实体与关系。
主体类型和客体类型只能取以下13类：{entity_list}。
关系只能取以下12类并保持规定方向：{relation_list}。
忽略时间、数值、整句描述和操作步骤。若文本定义了专业术语，将定义抽成关系“定义为”，不要改写成节点属性。参考范围和别名仍作为属性，不要建成关系。

{text_content}

请只返回JSON数组。没有明确的实体关系时返回 []。
"""


def extract_knowledge_from_node(node, client, model, parent_title="", grandparent_title="", counter=0, json_file=None, json_data=None, subject=""):
    """递归处理节点，抽取知识并添加结果
    
    Args:
        node: 当前处理的节点
        client: 抽取客户端实例
        model: 使用的模型名称
        parent_title: 父节点标题
        grandparent_title: 祖父节点标题
        counter: 已处理的内容计数器
        json_file: 当前处理的JSON文件路径
        json_data: 完整的JSON数据
        
    Returns:
        tuple: (更新后的计数器, 是否需要保存文件的标志)
    """
    save_flag = False
    current_title = node.get("title", "")
    
    # 处理当前节点的 content
    if "content" in node and node["content"]:
        for content_item in node["content"]:
            if content_item["type"] == "text" and content_item.get("content"):
                # 检查是否已有 result 字段且不为空数组，有则跳过
                if "result" in content_item and content_item["result"]:
                    print("    跳过已处理的内容（发现非空结果）")
                    continue
                
                # 如果存在空结果，提示将重新抽取
                if "result" in content_item and not content_item["result"]:
                    print("    发现空结果，将重新抽取")
                
                # 提取文本内容
                text_content = content_item.get("content", "")
                
                prompt = build_extraction_prompt(
                    text_content,
                    subject=subject,
                    chapter=grandparent_title,
                    section=parent_title,
                    heading=current_title,
                )
                
                # 获取模型响应
                response = client.chat(model, [{"role": "user", "content": prompt}])
                
                if response:
                    # 处理响应，确保是有效的JSON
                    json_response = process_json_response(response)
                    if json_response is not None:
                        # 将抽取结果添加到原JSON
                        content_item["result"] = json_response
                    else:
                        # 如果无法获取有效的JSON，添加空结果
                        content_item["result"] = []
                else:
                    content_item["result"] = []
                
                # 更新计数器
                counter += 1
                print(f"    已处理 {counter} 个内容块")
                
                # 每处理5个内容，保存一次文件
                if counter % 5 == 0 and json_file and json_data:
                    save_flag = True
                    save_json_file(json_file, json_data)
                    print(f"    已保存中间结果到 {os.path.basename(json_file)} (处理了 {counter} 个内容块)")
                
                # 添加短暂延迟避免过多请求
                time.sleep(0.5)
    
    # 递归处理子节点
    if "children" in node and node["children"]:
        for child in node["children"]:
            if child["type"] == "section":
                # 递归处理子章节，将当前标题作为父标题传递
                sub_counter, sub_save_flag = extract_knowledge_from_node(
                    child, client, model, 
                    parent_title=current_title,
                    grandparent_title=parent_title,
                    counter=counter,
                    json_file=json_file,
                    json_data=json_data,
                    subject=subject,
                )
                counter = sub_counter
                save_flag = save_flag or sub_save_flag
                
            elif child["type"] == "text" and child.get("content"):
                # 检查是否已有 result 字段且不为空数组，有则跳过
                if "result" in child and child["result"]:
                    print("    跳过已处理的内容（发现非空结果）")
                    continue
                
                # 如果存在空结果，提示将重新抽取
                if "result" in child and not child["result"]:
                    print("    发现空结果，将重新抽取")
                
                # 处理子文本内容
                text_content = child.get("content", "")
                
                prompt = build_extraction_prompt(
                    text_content,
                    subject=subject,
                    chapter=grandparent_title,
                    section=parent_title,
                    heading=current_title,
                )
                
                response = client.chat(model, [{"role": "user", "content": prompt}])
                
                if response:
                    json_response = process_json_response(response)
                    if json_response is not None:
                        child["result"] = json_response
                    else:
                        child["result"] = []
                else:
                    child["result"] = []
                
                # 更新计数器
                counter += 1
                print(f"    已处理 {counter} 个内容块")
                
                # 每处理5个内容，保存一次文件
                if counter % 5 == 0 and json_file and json_data:
                    save_flag = True
                    save_json_file(json_file, json_data)
                    print(f"    已保存中间结果到 {os.path.basename(json_file)} (处理了 {counter} 个内容块)")
                
                time.sleep(0.5)
    
    return counter, save_flag


def save_json_file(json_file, json_data):
    """保存JSON文件，带异常处理"""
    try:
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"    保存文件失败: {str(e)}")
        return False


def process_json_files(json_dir, client, model):
    """处理JSON目录下的所有文件，提取知识实体关系"""
    # 获取所有JSON文件
    json_files = sorted(glob.glob(os.path.join(json_dir, "*.json")))
    total_files = len(json_files)
    
    print(f"找到 {total_files} 个JSON文件")
    
    # 处理每个JSON文件
    for i, json_file in enumerate(json_files, 1):
        base_name = os.path.basename(json_file)
        print(f"处理文件 {i}/{total_files}: {base_name}")
        
        try:
            # 读取JSON内容
            with open(json_file, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            # 初始化计数器
            content_counter = 0
            file_modified = False
            
            # 获取 content_tree 并开始处理
            if "content_tree" in json_data:
                for node in json_data["content_tree"]:
                    if node["type"] == "section":
                        # 处理顶级章节节点
                        new_counter, need_save = extract_knowledge_from_node(
                            node, client, model, 
                            counter=content_counter,
                            json_file=json_file,
                            json_data=json_data,
                            subject=json_data.get("subject", ""),
                        )
                        content_counter = new_counter
                        file_modified = file_modified or need_save
                        
                    elif node["type"] == "text":
                        # 检查是否已有 result 字段且不为空数组，有则跳过
                        if "result" in node and node["result"]:
                            print("    跳过已处理的内容（发现非空结果）")
                            continue
                         
                        # 如果存在空结果，提示将重新抽取
                        if "result" in node and not node["result"]:
                            print("    发现空结果，将重新抽取")
                            
                        # 处理顶级文本节点
                        if node.get("content"):
                            text_content = node.get("content", "")
                            prompt = build_extraction_prompt(
                                text_content,
                                subject=json_data.get("subject", ""),
                            )
                            
                            response = client.chat(model, [{"role": "user", "content": prompt}])
                            
                            if response:
                                json_response = process_json_response(response)
                                if json_response is not None:
                                    node["result"] = json_response
                                else:
                                    node["result"] = []
                            else:
                                node["result"] = []
                            
                            # 更新计数器
                            content_counter += 1
                            print(f"    已处理 {content_counter} 个内容块")
                            
                            # 每处理5个内容，保存一次文件
                            if content_counter % 5 == 0:
                                save_json_file(json_file, json_data)
                                print(f"    已保存中间结果到 {base_name} (处理了 {content_counter} 个内容块)")
                                file_modified = True
                            
                            time.sleep(0.5)
            
            # 如果文件已修改但计数未达到5的倍数，保存一次
            if (content_counter % 5 != 0 or not file_modified) and content_counter > 0:
                save_json_file(json_file, json_data)
                print(f"    最终保存结果到 {base_name} (共处理了 {content_counter} 个内容块)")
            
            print(f"文件 {base_name} 处理完成，已添加知识抽取结果")
            
        except Exception as e:
            print(f"处理文件 {base_name} 时出错: {str(e)}")
        
        # 每个文件处理完后短暂延迟
        time.sleep(1)
    
    return True


def main():
    # 初始化客户端，添加系统提示词
    system = """
    你是护理学专业知识抽取专家。请从输入文本中抽取规范的护理/医学实体与关系，转换为知识图谱五元组（主体、主体类型、关系、客体、客体类型）。**质量优先于数量**：只抽取规范、明确的专业知识，绝不为凑数量而抽取无意义内容。

    ### 一、必须遵守的抽取规则（最重要）
    1. 主体(subject)与客体(object)必须是**简洁、规范的专业名词术语**（一般不超过12个字），能独立成立的医学/护理概念。
    2. **严禁**把下列内容当作实体（遇到请直接忽略，不要抽取）：
       - 时间/时刻/时长：如“24小时内”“3分钟后”“餐前1小时”“每2小时”“清晨2~6时”；
       - 数值/计量/范围：如“5~10ml”“38℃”“收缩压x2/3”“每周3次”；
       - 整句、长描述、操作步骤、注意事项、方法过程：如“用红色水笔在体温单上填写”“短期使用须定时松解约束带”；
       - 泛化空词：如“情况”“方法”“过程”“好处”“原因”“状态”“行为”“内容”；
       - 单个汉字、纯标点、纯数字。
    3. 关系(relation)只能从下方“关系类型”中选规范词，**不要把整句或操作描述当作关系**。
    4. 只抽取文本中明确表达的知识，不臆测、不扩写。
    5. 实体名称必须使用**规范的标准名**，去除修饰性词缀：例如“高血压病人/高血压控制/高血压治疗”一律抽为“高血压”，“心力衰竭治疗目标/突发心力衰竭”抽为“心力衰竭”，“妊娠糖尿病”统一为“妊娠期糖尿病”；不要保留“…病人/…者/…患者/…治疗/…控制/…诊断/…目标/…史/…的发生发展”等修饰。同义词与缩写请归一（如“心衰”=“心力衰竭”）。
    6. **疾病与人群必须分开抽取**：遇到“某病病人/某病患者/某病孕妇/某病儿童”等，应拆为“疾病”实体与“人群特征”实体两个，并用关系“适用于”连接，**不要**合并成一个实体（如“糖尿病病人”错误，应为 糖尿病[疾病] 与 病人[人群特征]）。

    ### 二、实体类型（subject_type / object_type 只能取其一）
    疾病、症状体征、并发症、药物、治疗、护理技术、护理诊断、检查指标、解剖生理、病因危险因素、人群特征、健康教育、名词解释

    ### 三、关系类型（共 12 类；relation 只能取其一；务必遵守方向：subject → object）
    - 导致 CAUSES：疾病/病因/药物/治疗 → 症状/并发症（因→果；**并发症亦归此类**，不单设“并发”关系）
    - 表现为 HAS_MANIFESTATION：疾病 → 症状/体征（疾病→其临床表现；**严禁**写成“症状→疾病”）
    - 风险因素 RISK_FACTOR：危险因素/行为/人群 → 疾病/并发症（**因素→疾病**，严禁反向）
    - 主治 TREATS：药物/治疗/护理 → 疾病/症状（“治疗/治愈/缓解”均归此类；用“主治”以区别于“治疗”这一实体）
    - 预防 PREVENTS：护理措施/防护 → 疾病/并发症
    - 禁忌 CONTRAINDICATED：药物/治疗/护理 → 人群/疾病/禁忌情形
    - 适用于 APPLIES_TO：护理技术/治疗 → 人群/情境/疾病
    - 实施方法 HAS_METHOD：护理技术/治疗 → 具体操作步骤
    - 评估观察 ASSESSED_BY：疾病/护理 → 需观察的指标或征象（或作为诊断依据）
    - 包含 INCLUDES：系统/整体/上位 → 器官/部件/下位（解剖层级、护理程序步骤）
    - 生理作用 PHYSIOLOGICAL：器官/结构 → 生理功能
    - 相关 RELATED_TO：实体 → 实体（弱关联兜底；**疾病/人群→健康教育内容亦归此类**，不单设“健康指导”关系；尽量少用）

    ### 四、术语定义与属性
    - 若文本在给专业术语下定义（“是指 / 是一种 / 定义为”），必须抽成关系，relation 使用“定义为”（对应 definition of / defined as）。主体是被定义术语，类型用“名词解释”；客体是简洁的概念名，不要把整句释义当作客体。
    - 检查指标的正常值或参考范围仍作为属性，不建关系。
    - 术语的别名、又称或简称仍作为 alias 属性，不建关系。

    ### 五、输出格式
    - 仅输出JSON数组，每个元素含 subject、subject_type、relation、object、object_type 五个字段；
    - 没有符合要求的知识时返回空数组 []；
    - 不要输出JSON以外的任何解释性文字。

    ### 六、示例
    正确示例：
    ```json
    [
      {"subject":"肺炎","subject_type":"疾病","relation":"表现为","object":"发热","object_type":"症状体征"},
      {"subject":"洋地黄","subject_type":"药物","relation":"主治","object":"心力衰竭","object_type":"疾病"},
      {"subject":"长期卧床","subject_type":"病因危险因素","relation":"风险因素","object":"压力性损伤","object_type":"并发症"}
    ]
    ```
    错误示例（**禁止**这样抽取）：
    ```json
    [
      {"subject":"24小时内","subject_type":"时间","relation":"有效期","object":"无菌包","object_type":"护理设备"},
      {"subject":"用红色水笔在体温单上填写","subject_type":"描述","relation":"方法","object":"体温","object_type":"生理指标"},
      {"subject":"餐前1小时","subject_type":"时间","relation":"实施时机","object":"服药","object_type":"治疗"}
    ]
    ```
    """

    extraction_temperature = float(os.environ.get("NEKG_EXTRACTION_TEMPERATURE", "0.2"))
    client = ExtractionClient(system=system, temperature=extraction_temperature)
    model = os.environ.get("NEKG_EXTRACTION_MODEL", "gpt-5.5")

    repo_root = Path(__file__).resolve().parents[1]
    configured = os.environ.get("NEKG_JSON_DIR", "")
    candidates = []
    if configured:
        configured_path = Path(configured)
        candidates.append(configured_path if configured_path.is_absolute() else repo_root / configured_path)
    candidates.extend([
        repo_root / "private_data" / "NEKG" / "json",
        Path(__file__).resolve().parent / "data" / "json",
    ])
    json_dir = next((str(path) for path in candidates if path.exists()), str(candidates[0]))

    # 确保JSON目录存在
    if not os.path.exists(json_dir):
        print(f"错误：找不到JSON目录 - {json_dir}")
        return

    # 处理文件
    success = process_json_files(json_dir, client, model)

    if success:
        print("护理知识抽取完成")
    else:
        print("护理知识抽取过程中出现错误")


if __name__ == "__main__":
 
    main()
