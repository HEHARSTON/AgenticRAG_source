import os
import sys
import json
import glob
import re
from pathlib import Path
from tqdm import tqdm
from py2neo import Graph, Node, Relationship, NodeMatcher

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nekg_schema import refine_triple

def connect_neo4j(uri, username, password):
    """连接Neo4j数据库"""
    try:
        graph = Graph(uri, auth=(username, password), name='neo4j')
        print("已成功连接到Neo4j数据库")
        return graph
    except Exception as e:
        print(f"连接Neo4j失败: {e}")
        return None

def clear_database(graph):
    """清空数据库中的所有节点和关系"""
    try:
        graph.run("MATCH (n) DETACH DELETE n")
        print("已清空数据库")
    except Exception as e:
        print(f"清空数据库失败: {e}")

def extract_chapter_number(filename):
    """从文件名中提取章节编号用于排序"""
    match = re.match(r'^(\d+)\.', os.path.basename(filename))
    if match:
        return int(match.group(1))
    return float('inf')  # 无法解析的放到最后

def create_hierarchy_nodes(graph, json_files):
    """创建整个层级结构的节点"""
    print("创建层级结构...")
    
    # 创建根节点
    root_node = Node("领域", name="护理学", level=0)
    graph.create(root_node)
    print("已创建根节点: 护理学")
    
    # 用于临时存储所有创建的节点，以便之后建立关系
    chapter_nodes = {
        "root": root_node  # 存储根节点
    }
    
    # 首先按章节编号排序文件
    sorted_files = sorted(json_files, key=extract_chapter_number)
    
    # 第一轮：创建所有章节节点和子章节节点
    for json_file in tqdm(sorted_files, desc="创建章节结构"):
        try:
            # 从文件名中提取主章节名
            file_basename = os.path.basename(json_file)
            chapter_match = re.match(r'^\d+\.(第[^\.]+章[^\.]+)\.json$', file_basename)
            if chapter_match:
                main_chapter_name = chapter_match.group(1)
            else:
                main_chapter_name = os.path.splitext(file_basename)[0]
            
            # 读取JSON内容
            with open(json_file, 'r', encoding='utf-8') as f:
                document = json.load(f)
            
            # 如果文件包含content_tree，则处理层级结构
            if "content_tree" in document:
                # 创建章节节点，与根节点相连
                main_chapter_node = Node("章节", name=main_chapter_name, level=1, file=file_basename)
                graph.create(main_chapter_node)
                chapter_nodes[main_chapter_name] = main_chapter_node
                
                # 创建根节点到章节节点的关系
                rel = Relationship(root_node, "包含", main_chapter_node)
                graph.create(rel)
                
                # 处理章节内的层级结构
                process_section_nodes(graph, document["content_tree"], main_chapter_node, main_chapter_name, chapter_nodes, level=2)
        
        except Exception as e:
            print(f"处理文件 {json_file} 时出错: {e}")
            print(f"错误详情 - 文件名: {file_basename}, 章节名: {main_chapter_name}")
            # 继续执行下一个文件
    
    return chapter_nodes

def process_section_nodes(graph, content_tree, parent_node, parent_name, chapter_nodes, level=2):
    """递归处理节点树，创建所有章节和子章节节点"""
    for item in content_tree:
        try:
            if item["type"] == "section":
                # 创建章节节点
                section_name = item["title"]
                full_section_name = f"{parent_name}_{section_name}" if parent_name else section_name
                
                section_node = Node("章节", name=section_name, full_path=full_section_name, level=level)
                graph.create(section_node)
                chapter_nodes[full_section_name] = section_node
                
                # 创建父节点到子节点的关系
                rel = Relationship(parent_node, "包含", section_node)
                graph.create(rel)
                
                # 递归处理子章节
                if "children" in item and item["children"]:
                    process_section_nodes(graph, item["children"], section_node, full_section_name, chapter_nodes, level + 1)
        except Exception as e:
            print(f"处理章节节点时出错: {e}")
            print(f"错误详情 - 父章节: {parent_name}, 当前章节: {item.get('title', '未知')}, 级别: {level}")
            print(f"节点内容: {json.dumps(item, ensure_ascii=False)[:200]}...")
            # 继续处理下一个节点
    

def import_knowledge_entities(graph, json_files, chapter_nodes):
    """导入知识实体和关系"""
    print("导入知识实体和关系...")
    
    # 使用NodeMatcher来查找已存在的节点
    matcher = NodeMatcher(graph)
    
    # 存储已创建的实体节点，避免重复创建
    entity_nodes = {}
    
    # 跟踪统计数据
    total_entities = 0
    total_relations = 0
    
    # 处理每个JSON文件
    for json_file in tqdm(json_files, desc="导入知识实体"):
        try:
            # 读取JSON内容
            with open(json_file, 'r', encoding='utf-8') as f:
                document = json.load(f)
            
            # 从文件名中提取主章节名
            file_basename = os.path.basename(json_file)
            chapter_match = re.match(r'^\d+\.(第[^\.]+章[^\.]+)\.json$', file_basename)
            if chapter_match:
                main_chapter_name = chapter_match.group(1)
            else:
                main_chapter_name = os.path.splitext(file_basename)[0]
            
            # 获取主章节节点
            main_chapter_node = chapter_nodes.get(main_chapter_name)
            if not main_chapter_node:
                print(f"警告: 找不到章节节点 '{main_chapter_name}'")
                print(f"可用的章节节点: {list(chapter_nodes.keys())[:10]}{'...' if len(chapter_nodes) > 10 else ''}")
                continue
            
            # 处理文档中的知识点
            if "content_tree" in document:
                entities, relations = process_content_knowledge(
                    graph, document["content_tree"], main_chapter_node, main_chapter_name, 
                    entity_nodes, matcher, chapter_nodes
                )
                total_entities += entities
                total_relations += relations
        
        except Exception as e:
            print(f"处理知识点导入时出错 {json_file}: {e}")
            print(f"错误详情 - 文件名: {os.path.basename(json_file)}")
            # 继续处理下一个文件
    
    return total_entities, total_relations

def process_content_knowledge(graph, content_tree, parent_node, parent_path, entity_nodes, matcher, chapter_nodes, current_path=None):
    """递归处理内容树中的知识点"""
    entities_count = 0
    relations_count = 0
    
    # 如果没有提供当前路径，使用父路径
    if current_path is None:
        current_path = parent_path
    
    for item in content_tree:
        try:
            # 处理章节
            if item["type"] == "section":
                section_name = item["title"]
                
                # 构建完整路径
                section_path = f"{parent_path}_{section_name}" if parent_path else section_name
                
                # 获取该章节的节点
                section_node = chapter_nodes.get(section_path)
                
                # 处理该章节下的直接内容
                if "content" in item and item["content"]:
                    for content_item in item["content"]:
                        if content_item["type"] == "text" and "result" in content_item:
                            # 处理文本中的知识点
                            section_entities, section_relations = process_entity_relations(
                                graph, content_item["result"], section_node, entity_nodes, matcher
                            )
                            entities_count += section_entities
                            relations_count += section_relations
                
                # 递归处理子内容
                if "children" in item and item["children"]:
                    child_entities, child_relations = process_content_knowledge(
                        graph, item["children"], section_node, section_path, 
                        entity_nodes, matcher, chapter_nodes
                    )
                    entities_count += child_entities
                    relations_count += child_relations
            
            # 处理文本
            elif item["type"] == "text" and "result" in item:
                # 处理知识点
                text_entities, text_relations = process_entity_relations(
                    graph, item["result"], parent_node, entity_nodes, matcher
                )
                entities_count += text_entities
                relations_count += text_relations
        
        except Exception as e:
            print(f"处理知识点时出错: {e}")
            print(f"错误详情 - 父路径: {parent_path}, 当前项类型: {item.get('type', '未知')}")
            print(f"当前项内容: {json.dumps(item, ensure_ascii=False)[:200]}...")
            # 继续处理下一个项
    
    return entities_count, relations_count

def process_entity_relations(graph, result, section_node, entity_nodes, matcher):
    """处理文本中抽取的实体和关系"""
    if not result or not isinstance(result, list):
        return 0, 0
    
    entities_created = 0
    relations_created = 0
    
    refined = []
    for item in result:
        triple = refine_triple(item)
        if triple is None:
            continue
        refined.append(triple)

    # 第一轮：创建实体
    for item in refined:
        try:
            # 提取五元组数据
            subject_name = item.get("subject")
            subject_type = item.get("subject_type")
            object_name = item.get("object")
            object_type = item.get("object_type")
            
            # 检查数据有效性
            if not subject_name or not object_name or not subject_type or not object_type:
                print(f"警告: 数据不完整 - {json.dumps(item, ensure_ascii=False)}")
                continue
            
            # 创建主体实体（如果不存在）- 使用merge
            if subject_name not in entity_nodes:
                subject_node = Node(subject_type, name=subject_name, knowledge_entity="true")
                graph.merge(subject_node, subject_type, "name")
                entity_nodes[subject_name] = subject_node
                entities_created += 1
                
                # 创建章节到实体的关系
                chapter_entity_rel = Relationship(section_node, "包含知识点", subject_node)
                graph.create(chapter_entity_rel)
            else:
                subject_node = entity_nodes[subject_name]
            
            # 创建客体实体（如果不存在）- 使用merge
            if object_name not in entity_nodes:
                object_node = Node(object_type, name=object_name, knowledge_entity="true")
                graph.merge(object_node, object_type, "name")
                entity_nodes[object_name] = object_node
                entities_created += 1
                
                # 创建章节到实体的关系
                chapter_entity_rel = Relationship(section_node, "包含知识点", object_node)
                graph.create(chapter_entity_rel)
            else:
                object_node = entity_nodes[object_name]
        
        except Exception as e:
            print(f"创建实体时出错: {e}, 数据: {json.dumps(item, ensure_ascii=False)}")
            print(f"章节节点: {section_node['name'] if section_node else '未知'}")
            # 继续处理下一个实体
    
    # 第二轮：创建关系
    for item in refined:
        try:
            subject_name = item.get("subject")
            object_name = item.get("object")
            relation_type = item.get("relation")
            
            if not subject_name or not object_name or not relation_type:
                print(f"警告: 关系数据不完整 - {json.dumps(item, ensure_ascii=False)}")
                continue
            
            # 防止创建自环节点
            if subject_name == object_name:
                print(f"跳过自环关系: {subject_name} -> {relation_type} -> {object_name}")
                continue
                
            if subject_name in entity_nodes and object_name in entity_nodes:
                subject_node = entity_nodes[subject_name]
                object_node = entity_nodes[object_name]
                
                # 创建实体间的关系
                entity_rel = Relationship(subject_node, relation_type, object_node)
                graph.create(entity_rel)
                relations_created += 1
            else:
                missing = []
                if subject_name not in entity_nodes:
                    missing.append(f"主体实体: {subject_name}")
                if object_name not in entity_nodes:
                    missing.append(f"客体实体: {object_name}")
                print(f"警告: 无法创建关系，实体不存在 - {', '.join(missing)}")
        
        except Exception as e:
            print(f"创建关系时出错: {e}, 数据: {json.dumps(item, ensure_ascii=False)}")
            # 继续处理下一个关系
    
    return entities_created, relations_created

def import_hierarchical_to_neo4j(json_dir, neo4j_uri, neo4j_username, neo4j_password):
    """按层级导入到Neo4j图谱"""
    try:
        # 连接Neo4j
        graph = connect_neo4j(neo4j_uri, neo4j_username, neo4j_password)
        if graph is None:
            return
        
        # 清空数据库
        clear_database(graph)
        
        # 获取所有JSON文件
        json_files = glob.glob(os.path.join(json_dir, "*.json"))
        print(f"找到 {len(json_files)} 个JSON文件")
        
        # 第1步：创建层级结构
        chapter_nodes = create_hierarchy_nodes(graph, json_files)
        print(f"已创建 {len(chapter_nodes)} 个章节节点")
        
        # 第2步：导入知识实体和关系
        total_entities, total_relations = import_knowledge_entities(graph, json_files, chapter_nodes)
        
        print(f"图谱导入完成。共创建 {len(chapter_nodes)} 个章节节点、{total_entities} 个知识实体和 {total_relations} 个关系")
    
    except Exception as e:
        print(f"导入过程中出现错误: {e}")
        print(f"错误详细信息: {json_dir}")

if __name__ == "__main__":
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
    neo4j_uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    neo4j_username = os.environ.get("NEO4J_USERNAME", "neo4j")
    neo4j_password = os.environ.get("NEO4J_PASSWORD")
    if not neo4j_password:
        raise RuntimeError("Set NEO4J_PASSWORD before importing the graph")
    
    # 执行导入
    import_hierarchical_to_neo4j(json_dir, neo4j_uri, neo4j_username, neo4j_password) 
