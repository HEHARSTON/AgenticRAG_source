import os
import re
import json
from pathlib import Path

md_dir = Path(os.environ.get("NEKB_MARKDOWN_DIR", "private_data/NEKB/markdown"))
json_dir = Path(os.environ.get("NEKG_JSON_DIR", "private_data/NEKG/json"))

# 确保输出目录存在
json_dir.mkdir(parents=True, exist_ok=True)

# 正则表达式匹配 Markdown 标题 (支持可选的前导空格)
header_re = re.compile(r'^\s*(#{1,6})\s+(.*)')

# 章节过滤规则
FILTER_PATTERNS = [
    '![](https://web-api',
    '扫二维码',
    '<table'
]

def contains_filter_pattern(text):
    """检查文本是否包含任何过滤模式"""
    if not text: # Handle None or empty strings
        return False
    return any(pattern in text for pattern in FILTER_PATTERNS)

def filter_nodes_recursively(nodes):
    """递归过滤节点列表。
    如果 section 的直接 content 包含过滤模式，则移除该 section 及其子节点。
    同时也会过滤掉 content 或 children 中仅包含过滤模式的 text 节点。
    """
    filtered_list = []
    for node in nodes:
        if node['type'] == 'text':
            # 保留不包含过滤模式的文本节点
            if not contains_filter_pattern(node.get('content')):
                filtered_list.append(node)
        elif node['type'] == 'section':
            # 1. 检查此 section 的直接 content 是否需要过滤整个 section
            should_filter_entire_section = False
            filtered_direct_content = []
            for item in node.get('content', []):
                if item['type'] == 'text':
                    if contains_filter_pattern(item.get('content')):
                        should_filter_entire_section = True
                        break # 找到一个就足够决定过滤整个 section
                    else:
                        filtered_direct_content.append(item)
                else: # 保留非文本类型的直接内容 (如果存在)
                    filtered_direct_content.append(item)

            # 2. 如果整个 section 不需要被过滤掉
            if not should_filter_entire_section:
                # 3. 递归过滤子节点
                filtered_children = filter_nodes_recursively(node.get('children', []))

                # 4. 只有当 section 有意义时才保留 (有标题，或过滤后的内容/子节点)
                #    并且其直接内容本身未触发过滤
                if node['title'] or filtered_direct_content or filtered_children:
                    new_section = {
                        "type": "section",
                        "level": node['level'],
                        "title": node['title'],
                        "content": filtered_direct_content, # 使用过滤后的直接内容
                        "children": filtered_children
                    }
                    filtered_list.append(new_section)
            # else: 如果 should_filter_entire_section 为 True，则直接跳过此节点，不加入 filtered_list

    return filtered_list

def finalize_text_block(text_lines, target_list):
    """将累积的文本行处理成文本块并添加到目标列表 (现在简化，因为过滤在后面)"""
    if text_lines:
        content = '\n'.join(text_lines).strip()
        if content:
            target_list.append({"type": "text", "content": content})
        text_lines.clear()

def parse_markdown(md_content, source_path):
    """解析 Markdown 内容并返回层级结构字典 (移除逐行过滤，添加后处理过滤)"""
    subject = re.sub(r"^\d+\.", "", source_path.stem)
    root = {"source_file": source_path.as_posix(), "subject": subject, "content_tree": []}
    node_stack = []  # 存储 (节点引用, 层级) 的元组
    current_text_lines = []

    lines = md_content.splitlines()

    # Helper to add text block to the correct place in the initial parse
    def add_text_block_to_structure():
        if not current_text_lines:
            return
        content_block = {"type": "text", "content": '\n'.join(current_text_lines).strip()}
        current_text_lines.clear()
        if not content_block["content"]: return # Don't add empty blocks initially

        if not node_stack:
            root["content_tree"].append(content_block)
        else:
             # Initially, text between headers goes to the parent's children
            node_stack[-1][0]["children"].append(content_block)

    for line in lines:
        header_match = header_re.match(line)

        if header_match:
            level = len(header_match.group(1))
            title = header_match.group(2).strip()

            # Finalize preceding text block
            add_text_block_to_structure()

            # Adjust node stack
            while node_stack and node_stack[-1][1] >= level:
                node_stack.pop()

            parent_list = root['content_tree'] if not node_stack else node_stack[-1][0]['children']

            new_node = {
                "type": "section",
                "level": level,
                "title": title,
                "content": [], # Initial content list (text directly under header)
                "children": []
            }
            parent_list.append(new_node)
            node_stack.append((new_node, level))

        else:
            # 非标题文本在章节层级统一过滤
            current_text_lines.append(line)

    # Finalize remaining text block at the end of the file
    # This text now belongs *initially* to the content of the last section
    if current_text_lines:
         content_block = {"type": "text", "content": '\n'.join(current_text_lines).strip()}
         if content_block["content"]:
             if not node_stack:
                 root['content_tree'].append(content_block)
             else:
                  # Add remaining text to the *content* of the last section node
                 node_stack[-1][0]['content'].append(content_block)

    # --- 后处理：应用递归过滤 --- 
    root['content_tree'] = filter_nodes_recursively(root['content_tree'])

    # 递归过滤空内容和无关章节

    return root

# 主程序
def main():
    try:
        md_files = sorted(
            [f for f in md_dir.iterdir() if f.is_file() and f.suffix == '.md'],
            key=lambda x: int(re.match(r'^(\d+)\.', x.name).group(1)) if re.match(r'^(\d+)\.', x.name) else float('inf')
        )
    except FileNotFoundError:
        print(f"错误：找不到 Markdown 目录 - {md_dir}")
        return
    except Exception as e:
        print(f"列出或排序 Markdown 文件时出错: {e}")
        return

    print(f"开始解析 {md_dir} 中的 Markdown 文件...")

    for md_file_path in md_files:
        print(f"  处理: {md_file_path.name}")
        json_file_name = md_file_path.stem + '.json'
        json_file_path = json_dir / json_file_name

        try:
            with open(md_file_path, 'r', encoding='utf-8') as f_md:
                md_content = f_md.read()

            parsed_data = parse_markdown(md_content, md_file_path)

            # Only write file if there's meaningful content left after filtering
            if parsed_data['content_tree']:
                with open(json_file_path, 'w', encoding='utf-8') as f_json:
                    json.dump(parsed_data, f_json, ensure_ascii=False, indent=2)
            else:
                print(f"    警告: 文件 {md_file_path.name} 过滤后内容为空，未生成 JSON 文件。")

        except Exception as e:
            print(f"    处理文件 {md_file_path.name} 时出错: {e}")

    print(f"\n处理完成。JSON 文件已保存到 {json_dir}")

if __name__ == "__main__":
    main() 
