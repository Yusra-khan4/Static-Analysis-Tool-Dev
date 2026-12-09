import re
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# =============================================================================
# 1. ENGINE (Supports: int, float, char, string, comments)
# =============================================================================
TOKEN_TYPES = [
    ('COMMENT',    r'//.*'), 
    ('KEYWORD',    r'\b(int|float|char|string|if|while|return)\b'),
    ('STRING',     r'".*?"'),
    ('NUMBER',     r'\d+(\.\d+)?'),
    ('IDENTIFIER', r'[a-zA-Z_][a-zA-Z0-9_]*'),
    ('OPERATOR',   r'==|<=|>=|&&|\|\||[=+*/-]|[><]'),
    ('SYMBOL',     r'[;{}()]'),
    ('SKIP',       r'[ \t\n]+'),
    ('MISMATCH',   r'.'),
]

class Token:
    def __init__(self, type, value, line):
        self.type, self.value, self.line = type, value, line
    def __repr__(self): return f"{self.type}: {self.value} (Line {self.line})"

def tokenize(code):
    tokens = []
    line_num = 1
    regex = '|'.join('(?P<%s>%s)' % pair for pair in TOKEN_TYPES)
    for mo in re.finditer(regex, code):
        kind, value = mo.lastgroup, mo.group()
        if kind == 'SKIP' or kind == 'COMMENT':
            line_num += value.count('\n')
            continue
        elif kind == 'MISMATCH':
            raise RuntimeError(f'Unexpected character {value!r} on line {line_num}')
        tokens.append(Token(kind, value, line_num))
    return tokens

class ASTNode:
    def __init__(self, type, value=None, children=None, line=0):
        self.type, self.value, self.line = type, value, line
        self.children = children if children else []

class Parser:
    def __init__(self, tokens):
        self.tokens, self.pos, self.errors = tokens, 0, []

    def peek(self): return self.tokens[self.pos] if self.pos < len(self.tokens) else None
    
    def consume(self, expected_type=None, expected_value=None):
        token = self.peek()
        if not token or (expected_type and token.type != expected_type) or (expected_value and token.value != expected_value):
            return None
        self.pos += 1
        return token

    def parse_program(self):
        nodes = []
        while self.peek():
            stmt = self.parse_statement()
            if stmt: nodes.append(stmt)
            else: break
        return ASTNode("PROGRAM", children=nodes)

    def parse_statement(self):
        token = self.peek()
        if not token: return None
        if token.value in ["int", "float", "char", "string"]: return self.parse_declaration()
        elif token.type == "IDENTIFIER": return self.parse_assignment()
        elif token.value == "if": return self.parse_if()
        elif token.value == "while": return self.parse_while()
        elif token.value == "return": return self.parse_return()
        elif token.value == "{": return self.parse_block()
        self.errors.append(f"Syntax Error: Unexpected {token.value} at line {token.line}")
        self.pos += 1
        return None

    def parse_declaration(self):
        type_token = self.consume()
        id_token = self.consume("IDENTIFIER")
        if self.peek() and self.peek().value == "=":
            self.consume("OPERATOR", "=")
            self.parse_expression()
        if not self.consume("SYMBOL", ";"):
            self.errors.append(f"Syntax Error: Missing ';' after declaration at line {type_token.line}")
        return ASTNode("DECLARATION", value=id_token.value if id_token else "ERR", line=type_token.line)

    def parse_assignment(self):
        id_token = self.consume("IDENTIFIER")
        self.consume("OPERATOR", "=")
        expr = self.parse_expression()
        self.consume("SYMBOL", ";")
        return ASTNode("ASSIGNMENT", value=id_token.value, children=[expr], line=id_token.line)

    def parse_if(self):
        line = self.consume().line
        self.consume("SYMBOL", "("); cond = self.parse_expression(); self.consume("SYMBOL", ")")
        body = self.parse_statement()
        return ASTNode("IF_STATEMENT", line=line, children=[cond, body])

    def parse_while(self):
        line = self.consume().line
        self.consume("SYMBOL", "("); cond = self.parse_expression(); self.consume("SYMBOL", ")")
        body = self.parse_statement()
        return ASTNode("WHILE_STATEMENT", line=line, children=[cond, body])

    def parse_return(self):
        line = self.consume().line
        expr = self.parse_expression(); self.consume("SYMBOL", ";")
        return ASTNode("RETURN", line=line, children=[expr] if expr else [])

    def parse_block(self):
        self.consume("SYMBOL", "{"); statements = []
        while self.peek() and self.peek().value != "}":
            stmt = self.parse_statement()
            if stmt: statements.append(stmt)
        self.consume("SYMBOL", "}")
        return ASTNode("BLOCK", children=statements)

    def parse_expression(self):
        left = self.consume()
        if self.peek() and self.peek().type == "OPERATOR":
            op = self.consume()
            right = self.parse_expression()
            return ASTNode("EXPRESSION", value=op.value, children=[ASTNode("VALUE", left.value if left else "?"), right])
        return ASTNode("VALUE", left.value if left else "None")

class SemanticAnalyzer:
    def __init__(self):
        self.symbol_table_data = {}
        self.symbol_table = set()
        self.used_variables = set()
        self.errors, self.warnings = [], []

    def analyze(self, node):
        if node.type == "PROGRAM":
            for child in node.children: self.analyze(child)
            unused = self.symbol_table - self.used_variables
            for var in unused: self.warnings.append(f"WARNING: Variable '{var}' declared but never used.")
        elif node.type == "DECLARATION":
            if node.value in self.symbol_table:
                self.errors.append(f"ERROR: Redeclaration of variable '{node.value}' at line {node.line}")
            self.symbol_table.add(node.value)
            self.symbol_table_data[node.value] = node.line
            if len(node.value) < 2: self.warnings.append(f"WARNING (Line {node.line}): Variable name '{node.value}' is too short.")
        elif node.type == "ASSIGNMENT":
            if node.value not in self.symbol_table: self.errors.append(f"ERROR: Undeclared variable '{node.value}' at line {node.line}")
            self.used_variables.add(node.value)
            for child in node.children: self.analyze(child)
        elif node.type == "VALUE":
            is_literal = node.value and (node.value.startswith('"') or node.value.replace('.','',1).isdigit())
            if node.value and not is_literal:
                if node.value not in self.symbol_table and node.value != "None":
                    self.errors.append(f"ERROR: Undeclared variable '{node.value}' at line {node.line}")
                self.used_variables.add(node.value)
        else:
            for child in node.children: self.analyze(child)

# =============================================================================
# 2. UI (Matplotlib Radar Chart Version)
# =============================================================================
class StaticAnalyzerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("STATIC ANALYSIS TOOL PRO COMPILER")
        self.root.geometry("1300x1000")
        self.root.configure(bg="#1e1e1e")

        self.colors = {
            "keyword": "#569cd6", "number": "#b5cea8", "comment": "#6a9955", "string": "#ce9178", "operator": "#c586c0",
            "error_line": "#4b1b1b", "R_HEADER": "#4ec9b0", "R_TOKEN": "#d4d4d4", "R_SYNTAX": "#9cdcfe",
            "R_ERROR": "#f44747", "R_WARN": "#dcdcaa", "R_AST": "#b5cea8"
        }

        self.status_var = tk.StringVar(value="Status: System Ready")
        self.status_bar = tk.Label(root, textvariable=self.status_var, bg="#333333", fg="white", 
                                  font=('Consolas', 11, 'bold'), anchor=tk.W, padx=15, pady=5)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        tk.Label(root, text="STATIC ANALYSIS TOOL PRO COMPILER", font=('Consolas', 20, 'bold'), bg="#1e1e1e", fg="#4ec9b0").pack(pady=10)

        btn_frame = tk.Frame(root, bg="#1e1e1e")
        btn_frame.pack(fill=tk.X, pady=5)
        tk.Button(btn_frame, text="📂 OPEN FILE", command=self.open_file, bg="#333333", fg="white", width=15).pack(side=tk.LEFT, padx=20)
        tk.Button(btn_frame, text="🚀 ANALYZE", command=self.run_analysis, bg="#0e639c", fg="white", font=('Arial', 10, 'bold'), width=18).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="🗑️ RESET", command=self.clear_all, bg="#333333", fg="white", width=15).pack(side=tk.RIGHT, padx=20)

        self.paned = tk.PanedWindow(root, orient=tk.HORIZONTAL, bg="#1e1e1e", sashwidth=4)
        self.paned.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

        editor_frame = tk.Frame(self.paned, bg="#1e1e1e")
        self.paned.add(editor_frame, width=550)
        self.line_nums = tk.Text(editor_frame, width=4, border=0, background="#1e1e1e", foreground="#858585", state='disabled', font=('Consolas', 12))
        self.line_nums.pack(side=tk.LEFT, fill=tk.Y)
        self.code_input = scrolledtext.ScrolledText(editor_frame, font=('Consolas', 12), bg="#1e1e1e", fg="#d4d4d4", insertbackground="white", undo=True, border=0)
        self.code_input.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        right_frame = tk.Frame(self.paned, bg="#1e1e1e")
        self.paned.add(right_frame, width=650)
        
        # Matplotlib Graph Section
        self.graph_frame = tk.Frame(right_frame, bg="#252526")
        self.graph_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.fig, self.ax = plt.subplots(figsize=(4, 3.5), subplot_kw=dict(polar=True))
        self.fig.patch.set_facecolor('#252526')
        self.ax.set_facecolor('#1e1e1e')
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.graph_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack()
        self.setup_empty_chart()

        tk.Label(right_frame, text="LIVE SYMBOL TABLE", bg="#1e1e1e", fg="#858585", font=('Consolas', 9, 'bold')).pack(anchor=tk.W)
        self.symbol_tree = ttk.Treeview(right_frame, columns=("Name", "Line"), show='headings', height=4)
        self.symbol_tree.heading("Name", text="Identifier"); self.symbol_tree.heading("Line", text="Line")
        self.symbol_tree.column("Name", width=100); self.symbol_tree.column("Line", width=50)
        self.symbol_tree.pack(fill=tk.X, pady=(0, 10))

        tk.Label(right_frame, text="ANALYSIS REPORT", bg="#1e1e1e", fg="#858585", font=('Consolas', 9, 'bold')).pack(anchor=tk.W)
        self.output_area = scrolledtext.ScrolledText(right_frame, font=('Consolas', 10), bg="#252526", fg="#d4d4d4", border=0)
        self.output_area.pack(fill=tk.BOTH, expand=True)

        self.setup_tags()
        self.code_input.bind("<KeyRelease>", self.on_content_change)

    def setup_empty_chart(self):
        self.ax.clear()
        self.ax.set_facecolor('#252526')
        self.ax.set_yticklabels([])
        self.ax.set_xticklabels([])
        self.ax.grid(color='#444444')
        self.canvas.draw()

    def update_chart(self, error_count, warn_count, lines):
        self.ax.clear()
        categories = ['Safety', 'Cleanliness', 'Documentation', 'Complexity']
        
        # Scoring logic
        safety = max(0, 100 - (error_count * 20))
        clean = max(0, 100 - (warn_count * 10))
        doc = min(100, (lines * 5)) # Just a placeholder metric
        comp = max(0, 100 - (lines * 2))

        values = [safety, clean, doc, comp]
        num_vars = len(categories)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]

        self.ax.fill(angles, values, color='#4ec9b0', alpha=0.3)
        self.ax.plot(angles, values, color='#4ec9b0', linewidth=2)
        self.ax.set_thetagrids(np.degrees(angles[:-1]), categories, color='white', fontfamily='Consolas')
        self.ax.set_ylim(0, 100)
        self.ax.grid(color='#444444')
        self.canvas.draw()

    def setup_tags(self):
        for tag, color in self.colors.items():
            if tag == "error_line": self.code_input.tag_configure(tag, background=color)
            elif tag.startswith("R_"): self.output_area.tag_configure(tag, foreground=color, font=('Consolas', 10, 'bold' if "HEADER" in tag else 'normal'))
            else: self.code_input.tag_configure(tag, foreground=color)

    def on_content_change(self, event=None):
        lines = self.code_input.get("1.0", tk.END).count('\n')
        self.line_nums.config(state='normal'); self.line_nums.delete("1.0", tk.END)
        for i in range(1, lines + 1): self.line_nums.insert(tk.END, f"{i}\n")
        self.line_nums.config(state='disabled')
        for tag in ["keyword", "number", "comment", "operator", "string"]: self.code_input.tag_remove(tag, "1.0", tk.END)
        content = self.code_input.get("1.0", tk.END)
        patterns = {"keyword": r'\b(int|float|char|string|if|while|return)\b', "number": r'\b\d+(\.\d+)?\b', 
                   "string": r'".*?"', "comment": r'//.*', "operator": r'[=+*/%<>!-]' }
        for tag, pattern in patterns.items():
            for match in re.finditer(pattern, content):
                self.code_input.tag_add(tag, f"1.0 + {match.start()} chars", f"1.0 + {match.end()} chars")

    def get_ast_structure(self, node, level=0):
        prefix = "  " * level
        icon = "📁" if node.type == "PROGRAM" else "⚙️" if "STATEMENT" in node.type else "📄"
        result = f"{prefix}└── {icon} {node.type} ({node.value if node.value else ''})\n"
        for child in node.children: result += self.get_ast_structure(child, level + 1)
        return result

    def run_analysis(self):
        self.code_input.tag_remove("error_line", "1.0", tk.END)
        code = self.code_input.get(1.0, tk.END).strip()
        if not code: return
        try:
            tokens = tokenize(code)
            p = Parser(tokens); ast = p.parse_program()
            sa = SemanticAnalyzer(); sa.analyze(ast)

            all_errors = p.errors + sa.errors
            self.update_chart(len(all_errors), len(sa.warnings), code.count('\n'))

            for i in self.symbol_tree.get_children(): self.symbol_tree.delete(i)
            for var, line in sa.symbol_table_data.items(): self.symbol_tree.insert("", tk.END, values=(var, line))

            if all_errors: 
                self.status_var.set(f"Status: FAILED ({len(all_errors)} Errors)"); self.status_bar.configure(bg="#a31515")
            elif sa.warnings:
                self.status_var.set(f"Status: PASSED with Warnings ({len(sa.warnings)})"); self.status_bar.configure(bg="#85a300")
            else:
                self.status_var.set("Status: PASSED (Clean)"); self.status_bar.configure(bg="#2d8a39")

            self.output_area.delete(1.0, tk.END)
            self.output_area.insert(tk.END, "--- STATIC ANALYSIS REPORT ---\n\n", "R_HEADER")
            self.output_area.insert(tk.END, "1. TOKENS DETECTED:\n", "R_HEADER")
            self.output_area.insert(tk.END, "\n".join([str(t) for t in tokens]) + "\n\n", "R_TOKEN")
            self.output_area.insert(tk.END, "2. SYNTAX STATUS:\n", "R_HEADER")
            self.output_area.insert(tk.END, "PASSED\n\n" if not p.errors else "FAILED\n"+"\n".join(p.errors)+"\n\n", "R_SYNTAX" if not p.errors else "R_ERROR")
            self.output_area.insert(tk.END, "3. SEMANTIC ISSUES:\n", "R_HEADER")
            self.output_area.insert(tk.END, "None\n\n" if not sa.errors else "\n".join(sa.errors)+"\n\n", "R_SYNTAX" if not sa.errors else "R_ERROR")
            self.output_area.insert(tk.END, "4. QUALITY WARNINGS:\n", "R_HEADER")
            self.output_area.insert(tk.END, "None\n\n" if not sa.warnings else "\n".join(sa.warnings)+"\n\n", "R_WARN")
            self.output_area.insert(tk.END, "5. ABSTRACT SYNTAX TREE:\n", "R_HEADER")
            self.output_area.insert(tk.END, self.get_ast_structure(ast), "R_AST")

            report_text = self.output_area.get(1.0, tk.END)
            save_path = filedialog.asksaveasfilename(title="Save Analysis Report", defaultextension=".txt", filetypes=[("Text Report", "*.txt")])
            if save_path:
                with open(save_path, "w", encoding="utf-8") as f: f.write(report_text)
                messagebox.showinfo("Saved", "Report successfully saved!")

        except Exception as e: messagebox.showerror("Error", str(e))

    def open_file(self):
        path = filedialog.askopenfilename()
        if path:
            with open(path, "r") as f: self.code_input.delete(1.0, tk.END); self.code_input.insert(tk.END, f.read())
            self.on_content_change()
            self.status_var.set(f"Status: Loaded {os.path.basename(path)}")
            self.status_bar.configure(bg="#007acc")

    def clear_all(self):
        self.code_input.delete(1.0, tk.END)
        self.output_area.delete(1.0, tk.END)
        self.setup_empty_chart()
        self.status_var.set("Status: Ready")
        self.status_bar.configure(bg="#333333")
        for i in self.symbol_tree.get_children(): self.symbol_tree.delete(i)

if __name__ == "__main__":
    root = tk.Tk(); app = StaticAnalyzerGUI(root); root.mainloop()