# -----------------------------
# Imports
# -----------------------------
import os
import re
import requests, time, json, random
import networkx as nx
from pyvis.network import Network
from tqdm import tqdm
from Bio import Entrez
import xml.etree.ElementTree as ET
from json_repair import repair_json  # <--- NEW
from openai import OpenAI

os.environ["NVIDIA_API_KEY"] ='api_key'

# -----------------------------
# 1. Setup NVIDIA client
# -----------------------------
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ.get("NVIDIA_API_KEY")
)

SYSTEM_PROMPT = """
You are an expert biomedical text-mining assistant.
From the provided PubMed title+abstract, extract biologically precise facts as JSON.

Only include entities of these types:
- Target (gene/protein)
- Pathway (named biological pathways or signaling cascades)
  Examples: MAPK signaling, PI3K–AKT signaling, RTK signaling, Wnt/β-Catenin signaling, Hedgehog signaling, TGF-β signaling, TLR signaling, JAK–STAT signaling, NF-κB signaling, TCR signaling, BCR signaling, Pentose phosphate pathway, Fatty acid synthesis, TCA cycle, Oxidative phosphorylation, Beta-oxidation, Unfolded protein response, DNA damage response, Intrinsic apoptosis, Extrinsic apoptosis
- Mechanism (concise disease mechanism phrase)
  Examples: Amyloid plaque formation, Antigenic shift, Autoimmune response, Bacterial toxin release, Cellular senescence, Chronic inflammation, Cytokine storm, Demyelination, Endothelial dysfunction, Epigenetic alteration, Fibrotic remodeling, Immune evasion, Insulin resistance, Ion channel disruption, Metabolic reprogramming, Mitochondrial dysfunction, Oncogene activation, Oxidative stress, Protein misfolding & aggregation, Synaptic dysfunction, Tumor suppressor inactivation, Uncontrolled cell proliferation, Viral hijacking
- Phenotype (clinical or experimental phenotype)
  Examples: Anxiety, Atrophy, Depression, Edema, Fatigue, Hypertrophy, Hypertension, Insomnia, Pain, Psychosis, Seizure, Tremor

Focus on the 7 specific targets if present: {targets}.

Return a compact JSON with keys exactly:
{{
  "pmid": "...",
  "targets": [ {{"name": "..."}} ],
  "pathways": [ {{"name": "..."}} ],
  "mechanisms": [ {{"name": "..."}} ],
  "phenotypes": [ {{"name": "..."}} ],
  "relations": [
    {{
      "source_type": "Target|Pathway|Mechanism|Phenotype|Disease",
      "source": "string",
      "relation": "activates|inhibits|associated_with|causes|part_of|modulates|biomarker_of|leads_to|treated_by|risk_for|interacts_with",
      "target_type": "Target|Pathway|Mechanism|Phenotype|Disease",
      "target": "string",
      "evidence": "short quote or rationale",
      "pmid": "PMID"
    }}
  ]
}}

Rules:
- All relations must be **direct** between the 7 targets and pathways, mechanisms, phenotypes, or the disease.
- Do not create indirect links via other targets or intermediates (e.g., Target → Target → Pathway is not allowed).
- Use only information evident from the text; avoid speculation.
- Normalize gene targets to HGNC-like symbols if clear (e.g., AKT1, JAK2).
- Deduplicate items within each array.
- Keep 'relations' concise; 3–10 high-confidence links per paper.
- Include the Disease node as 'Disease' type with name "{disease}" where appropriate.
"""

# -----------------------------
# Retry wrapper for NVIDIA API calls
# -----------------------------
def call_nvidia_with_retry(messages, max_retries=5, base_delay=2):
    """Call NVIDIA API with retries + exponential backoff"""
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model="openai/gpt-oss-20b",  # <--- pick NVIDIA-supported model
                messages=messages,
                temperature=0.8,
                top_p=0.9,
                reasoning_effort="medium",
                max_tokens=8192
            )
            # return completion.choices[0].message.content
            if completion and completion.choices:
                return completion.choices[0].message.content
            else:
                print(f"[NVIDIA Warning] Empty response at attempt {attempt+1}")
        except Exception as e:
            wait_time = base_delay * (2 ** attempt) + random.uniform(0, 1)
            print(f"[NVIDIA retry {attempt+1}/{max_retries}] Error: {e}. Waiting {wait_time:.1f}s")
            time.sleep(wait_time)
    raise RuntimeError("NVIDIA API failed after retries")


# -----------------------------
# 2. PubMed Search & Fetch
# -----------------------------
Entrez.email = "name@gmail.com"  # required by NCBI

def search_pubmed(query, retmax=4):
    handle = Entrez.esearch(db="pubmed", term=query, retmax=retmax, sort="relevance")
    record = Entrez.read(handle)
    handle.close()
    return record["IdList"]

def fetch_pubmed_records(pmids):
    if not pmids:
        return []
    handle = Entrez.efetch(db="pubmed", id=",".join(pmids), rettype="xml", retmode="text")
    records = Entrez.read(handle)
    output = []
    for article in records["PubmedArticle"]:
        pmid = str(article["MedlineCitation"]["PMID"])
        title = article["MedlineCitation"]["Article"]["ArticleTitle"]
        abstract = ""
        if "Abstract" in article["MedlineCitation"]["Article"]:
            abstract = " ".join(article["MedlineCitation"]["Article"]["Abstract"]["AbstractText"])
        output.append({"pmid": pmid, "title": title, "abstract": abstract})
    return output

def collect_pubmed_data(disease, targets, per_pair=4):
    all_records = []
    for target in targets:
        query = f"{disease} AND {target}"
        pmids = search_pubmed(query, retmax=per_pair)
        records = fetch_pubmed_records(pmids)
        for r in records:
            r["query"] = query
        all_records.extend(records)
        time.sleep(1)  # polite delay for NCBI
    return all_records


# -----------------------------
# 3. Extract entities & relations
# -----------------------------

def safe_json_parse(text, pmid):
    """Try multiple strategies to repair/parse JSON and ensure dict output"""

    # Extract JSON block between ```json ... ```
    match = re.search(r"```json(.*?)```", text, re.S)
    if match:
        text = match.group(1).strip()

    # Step 1: direct parse
    try:
        data = json.loads(text)
    except:
        data = None

    # Step 2: repair with json_repair if direct failed
    if data is None:
        try:
            fixed = repair_json(text)
            data = json.loads(fixed)
        except:
            data = None

    # Step 3: truncate to last closing brace if still failing
    if data is None and "}" in text:
        try:
            truncated = text[: text.rfind("}") + 1]
            data = json.loads(truncated)
        except:
            data = None

    # Final normalization: guarantee dict output
    if isinstance(data, dict):
        return data
    elif isinstance(data, list):
        # Wrap list inside dict so downstream `.get()` is safe
        return {"pmid": pmid, "parsed_list": data}
    elif isinstance(data, str):
        return {"pmid": pmid, "raw_text": data}
    else:
        print(f"❌ Failed to parse JSON for PMID {pmid}")
        return {"pmid": pmid, "raw_text": text}


def extract_entities(record, disease, targets):
    text = f"Title: {record['title']}\n\nAbstract: {record['abstract']}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(disease=disease, targets=", ".join(targets))},
        {"role": "user", "content": f"PMID: {record['pmid']}\n\n{text}"}
    ]

    response_text = call_nvidia_with_retry(messages)

    # data = safe_json_parse(response_text, record["pmid"])
    # if data:
    #     return data

    data = safe_json_parse(response_text, record["pmid"])
    if isinstance(data, dict):
        all_data.append(data)
    else:
        print(f"[Warning] Skipped non-dict data for PMID {record['pmid']}")


    # Retry once with stricter instructions
    retry_messages = messages + [
        {"role": "user", "content": "Please ONLY return a valid compact JSON object, nothing else."}
    ]
    response_text = call_nvidia_with_retry(retry_messages)
    return safe_json_parse(response_text, record["pmid"])



# -----------------------------
# 4. Build NetworkX graph
# -----------------------------

def build_graph(all_data):
    G = nx.Graph()

    for paper in all_data:
        pmid = paper.get("pmid", "")

        # Targets
        for t in paper.get("targets", []):
            name = t["name"] if isinstance(t, dict) else str(t)
            G.add_node(name, type="Target")

        # Pathways
        for p in paper.get("pathways", []):
            name = p["name"] if isinstance(p, dict) else str(p)
            G.add_node(name, type="Pathway")

        # Mechanisms
        for m in paper.get("mechanisms", []):
            name = m["name"] if isinstance(m, dict) else str(m)
            G.add_node(name, type="Mechanism")

        # Phenotypes
        for ph in paper.get("phenotypes", []):
            name = ph["name"] if isinstance(ph, dict) else str(ph)
            G.add_node(name, type="Phenotype")

        # Now add edges
        for t in paper.get("targets", []):
            tname = t["name"] if isinstance(t, dict) else str(t)
            for m in paper.get("mechanisms", []):
                mname = m["name"] if isinstance(m, dict) else str(m)
                G.add_edge(tname, mname, pmid=pmid, evidence="Mechanism")

            for p in paper.get("pathways", []):
                pname = p["name"] if isinstance(p, dict) else str(p)
                G.add_edge(tname, pname, pmid=pmid, evidence="Pathway")

            for ph in paper.get("phenotypes", []):
                phname = ph["name"] if isinstance(ph, dict) else str(ph)
                G.add_edge(tname, phname, pmid=pmid, evidence="Phenotype")

    return G

# -----------------------------
# 6. Save & Load Knowledge Graph
# -----------------------------
def save_graph_json(G, filename="knowledge_graph.json"):
    data = {
        "nodes": [{"id": node, **attrs} for node, attrs in G.nodes(data=True)],
        "edges": [{"source": u, "target": v, **attrs} for u, v, attrs in G.edges(data=True)]
    }
    with open(filename, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Graph JSON saved to {filename}")

def load_graph_json(filename="knowledge_graph.json"):
    with open(filename, "r") as f:
        data = json.load(f)

    G = nx.DiGraph()
    for node in data["nodes"]:
        node_id = node.pop("id")
        G.add_node(node_id, **node)
    for edge in data["edges"]:
        u = edge.pop("source")
        v = edge.pop("target")
        G.add_edge(u, v, **edge)
    print(f"Graph loaded from {filename}")
    return G

# -----------------------------
# Main Execution
# -----------------------------
if __name__ == "__main__":
    disease = "non-alcoholic steatohepatitis"
    targets = ["NLRP3", "PPARA", "TNF", "SERPINE1", "FABP4", "KRT18", "FGF21"]

    print("Fetching PubMed records...")
    records = collect_pubmed_data(disease, targets, per_pair=5)

    all_data = []
    for rec in tqdm(records, desc="Processing PubMed records"):
        data = extract_entities(rec, disease, targets)
        if data:
            all_data.append(data)
        time.sleep(1.5)  # buffer for Groq rate-limit

    G = build_graph(all_data)

    save_graph_json(G, "nash_kg.json")




from pathlib import Path


def visualize_graph(
    G,
    output_file="graph.html",
    layout="force",
    autoscale=True,
    spacing_factor=1.5,
    iterations=50,
    threshold=1e-4,
    fixed_nodes=None,
    init_pos=None,
    seed=42,
    legend_map=None   # <-- NEW (dict of {group_name: description})
):
    """
    Visualize a NetworkX graph with PyVis.

    Args:
        G (networkx.Graph): Graph to visualize
        output_file (str): Path to save the HTML file
        layout (str): One of "force", "hierarchical", "fixed"
        autoscale (bool): If True, scale node sizes by degree
        spacing_factor (float): Controls spacing in fixed layout (higher = more spread)
        iterations (int): Iterations for spring_layout (fixed layout only)
        threshold (float): Precision stopping threshold (fixed layout only)
        fixed_nodes (list): Nodes to keep fixed in spring_layout
        init_pos (dict): Optional initial positions {node: (x,y)} for spring_layout
        seed (int): Random seed for reproducibility
    """
    from pyvis.network import Network
    import networkx as nx
    import json

    net = Network(height="750px", width="100%", bgcolor="#ffffff", font_color="black")

    # store colors per group while adding nodes
    group_colors = {}

    # Layout settings
    if layout == "hierarchical":
        options = {
            "layout": {"hierarchical": {"enabled": True, "direction": "UD", "sortMethod": "hubsize"}},
            "physics": {"enabled": False}
        }
        net.set_options(json.dumps(options))

    elif layout == "fixed":
        # Pre-compute positions with NetworkX spring layout
        pos = nx.spring_layout(
            G,
            k=spacing_factor,
            iterations=iterations,
            threshold=threshold,
            fixed=fixed_nodes,
            pos=init_pos,
            seed=seed
        )

        # --- Node size scaling ---
        if autoscale:
            degrees = dict(G.degree())
            min_size, max_size = 10, 40
            min_deg, max_deg = min(degrees.values(), default=1), max(degrees.values(), default=1)

            def scale_size(deg):
                if max_deg == min_deg:
                    return (min_size + max_size) // 2
                return min_size + (deg - min_deg) * (max_size - min_size) / (max_deg - min_deg)
        else:
            def scale_size(_): return 20

        # Add nodes with fixed positions
        for node, data in G.nodes(data=True):
            x, y = pos[node]
            size = scale_size(G.degree(node))
            color = data.get("color", "#97c2fc")
            group = data.get("type", "default")
            net.add_node(
                node,
                label=node,
                title=str(data),
                group=group,
                size=size,
                x=float(x*200),
                y=float(y*200),
                fixed=False,
                physics=False,
                color=color
            )
            group_colors[group] = color

        # Add edges
        for u, v, data in G.edges(data=True):
            net.add_edge(u, v, title=data.get("relation", ""))

    else:  # "force"
        options = {
            "physics": {
                "enabled": True,
                "stabilization": {"iterations": 250},
                "repulsion": {
                    "centralGravity": 0.01,
                    "springLength": 200,
                    "springConstant": 0.02,
                    "nodeDistance": 180,
                    "damping": 0.09
                }
            }
        }
        net.set_options(json.dumps(options))

        # --- Node size scaling ---
        if autoscale:
            degrees = dict(G.degree())
            min_size, max_size = 10, 40
            min_deg, max_deg = min(degrees.values(), default=1), max(degrees.values(), default=1)

            def scale_size(deg):
                if max_deg == min_deg:
                    return (min_size + max_size) // 2
                return min_size + (deg - min_deg) * (max_size - min_size) / (max_deg - min_deg)
        else:
            def scale_size(_): return 20

        # Add nodes
        for node, data in G.nodes(data=True):
            size = scale_size(G.degree(node))
            color = data.get("color", "#97c2fc")
            group = data.get("type", "default")
            net.add_node(
                node,
                label=node,
                title=str(data),
                group=group,
                size=size,
                color=color
            )
            group_colors[group] = color

        # Add edges
        for u, v, data in G.edges(data=True):
            net.add_edge(u, v, title=data.get("relation", ""))

    # Save output
    net.write_html(output_file)

    # --- Add Legend if provided ---
    if legend_map:
        legend_html = "<div style='padding:10px; font-family:Arial;'>"
        legend_html += "<h4>Legend</h4>"
        for group, info in legend_map.items():
            # legend_map should be { "Targets": {"desc": "...", "color": "#hex"}, ... }
            desc = info.get("desc", group)
            color = info.get("color", "#cccccc")
            legend_html += (
                f"<div style='margin:4px;'>"
                f"<span style='display:inline-block;width:15px;height:15px;background:{color};margin-right:6px;'></span>{desc}</div>"
            )
        legend_html += "</div>"

        # Insert legend at end of body
        html_path = Path(output_file)
        html_text = html_path.read_text()
        html_text = html_text.replace("</body>", legend_html + "</body>")
        html_path.write_text(html_text)


    print(f"Graph visualization saved to {output_file} with layout='{layout}', autoscale={autoscale}, spacing_factor={spacing_factor}")


init_pos = {
    "TNF": (0, 0)
    # "NLRP3": (0.5, 0)
}
legend_map = {
    "Targets": {"desc": "Targets (blue nodes)", "color": "blue"},
    "Pathways": {"desc": "Pathways (yellow nodes)", "color": "yellow"},
    "Mechanisms": {"desc": "Mechanisms (red nodes)", "color": "red"},
    "Phenotypes": {"desc": "Phenotypes (green nodes)", "color": "green"},
}

visualize_graph(
    G,
    "nash_kg_fixed5.html",      # x=float(x*300), fixed=False,
    layout="fixed",
    fixed_nodes=["TNF"],
    init_pos=init_pos,
    spacing_factor=1.2, 
    legend_map=legend_map
)


