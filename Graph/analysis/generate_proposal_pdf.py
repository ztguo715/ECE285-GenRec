"""Generate project proposal PDF."""
from fpdf import FPDF


class ProposalPDF(FPDF):
    def header(self):
        pass

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def main():
    pdf = ProposalPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=25)

    # Title
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "CSE 240B Project Proposal", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(
        0, 8,
        "Breaking the Sequential Bottleneck in Autoregressive",
        align="C", new_x="LMARGIN", new_y="NEXT",
    )
    pdf.cell(
        0, 8,
        "Inference via Compute-to-Memory Trading",
        align="C", new_x="LMARGIN", new_y="NEXT",
    )
    pdf.ln(4)

    # Authors
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, "Zitian Guo (A69044402),  Yixian Wang (A69044452)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(8)

    # Body
    pdf.set_font("Helvetica", "", 11)
    line_h = 6

    para1 = (
        "Autoregressive generative models achieve state-of-the-art accuracy in sequential "
        "recommendation, but their inference pipeline is fundamentally sequential: beam search "
        "requires L serial decoder passes, where computation scales as O(L * B) transformer "
        "forward passes (L = sequence depth, B = beam width). This creates a pipeline bubble "
        "analogous to branch-dependent instruction chains in superscalar processors -- each "
        "decode step depends on the previous step's output, preventing any form of "
        "instruction-level or data-level parallelism."
    )
    pdf.multi_cell(0, line_h, para1)
    pdf.ln(3)

    para2 = (
        "This project investigates trading compute for memory by replacing the sequential "
        "multi-step transformer decoding with a two-stage architecture inspired by hardware "
        "prefetching and cache hierarchy design:"
    )
    pdf.multi_cell(0, line_h, para2)
    pdf.ln(3)

    # Stage 1
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, line_h, "Stage 1: Parallel Lookup", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    stage1 = (
        "Execute only the first decoder layer (1 transformer pass) to obtain a coarse hidden "
        "state. A lightweight projector -- analogous to a hardware address translator -- maps "
        "it into a pre-built embedding index constructed offline via teacher forcing. This "
        "replaces multiple sequential transformer passes with a single parallel "
        "nearest-neighbor search over candidate vectors. The offline index construction "
        "mirrors the concept of pre-filling a cache hierarchy: intermediate decoder states "
        "are extracted and organized by their semantic ID prefix, similar to set-associative "
        "cache indexing."
    )
    pdf.multi_cell(0, line_h, stage1)
    pdf.ln(3)

    # Stage 2
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, line_h, "Stage 2: Selective Recomputation", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    stage2 = (
        "The top-N candidates from Stage 1 undergo generative reranking with a critical "
        "optimization: the encoder output is computed once and cached, then reused across all "
        "candidates via batched decoder forward passes -- a direct application of the data "
        "reuse principle central to cache hierarchy design."
    )
    pdf.multi_cell(0, line_h, stage2)
    pdf.ln(3)

    # Expected Results
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, line_h, "Expected Results", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    expected = (
        "We expect this architecture to achieve comparable accuracy to the baseline "
        "autoregressive model while delivering significant throughput improvement by "
        "eliminating the sequential dependency chain in beam search. We will profile the "
        "compute vs. memory-access breakdown, analyze the roofline model to characterize "
        "whether each stage is compute-bound or memory-bound, and evaluate the trade-off "
        "curve between speedup and accuracy across different configurations."
    )
    pdf.multi_cell(0, line_h, expected)

    out_path = "/home/evan/GenRec_inference/Graph/analysis/CSE240B_Project_Proposal.pdf"
    pdf.output(out_path)
    print(f"PDF saved to {out_path}")


if __name__ == "__main__":
    main()
