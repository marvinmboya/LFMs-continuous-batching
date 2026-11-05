Done — python test_lfm.py -p "What is hello in spanish?" → ALL LAYERS PASS, verified on three different prompts (all positions' argmax agree, embeddings bit-exact, RoPE tables exact, all 137 weight bins verified bit-exact).
What was built
binds/lfm_c.cpp — torch extension binder around the pure-C engine, no existing C file touched:
- init_model(seq_len, batch, threads) / forward_model(token_ids, capture=True) / reset_cache() / free_model() / rope_tables()
- forward_model replicates model/lfm.c's graph exactly and clones out 18 capture points (embed → 16 layer outputs → final norm) + logits
- Only C++-safe C headers are included; backbone() and destroy_model_buffers are declared manually (their headers use new as a param name, which C++ rejects)
test_lfm.py — the assert harness:
- Gate 0a: all 137 fp32 weight bins are bit-exact vs the dequantized BF16 HF checkpoint (atol=0) — this caught and revealed the real C layouts: each wqkv projection is stored as a separate W.t() block, and ffw1/ffv/ffw2/lin_out/wo are stored transposed [d_model, N]
- Gate 0b: RoPE cos/sin tables match
- Per layer: fp64 cosine similarity + torch.testing.assert_close per stage — hidden layers pass at rtol=1e-4/atol=1e-5 (backend kernels give ≈5e-5 agreement), final norm 1e-3/1e-3, logits 4e-3/5e-2 (real rel-error ≈1.3e-3 at large logits; argmax gap 2.26)
Build quirks solved along the way
- torch compiles .c with the C++ compiler → breaks this C code, so the engine is precompiled into .cache/lfm_objs/liblfm_engine.a with brew clang (-fopenmp, ArmPL) and linked behind the binder — mirroring the Makefile
- Homebrew LLVM 20's libc++ is broken for <complex> → the .cpp binder builds with the default Apple clang++ (only needs libomp's omp.h, which ships inside torch/include)
- No -lomp: torch already loads its own libomp; a second copy aborts with OMP Error #15 — the extension's omp_* symbols resolve to the loaded copy via -undefined dynamic_lookup
Defaults are all CLI-overridable (--rtol/--atol/--norm-*/--logit-*/--threads). A natural phase 2 is decode-step comparison with both caches in sync using reset_cache() + repeated 1-token forward_model calls — say the word if you want it.