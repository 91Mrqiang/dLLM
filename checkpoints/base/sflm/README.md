# S-FLM TinyGSM MDLM checkpoint

Status: downloaded and SHA256-verified on 2026-12-10.

- Repository: `jdeschena/s-flm`
- Revision: `3ec8edc326c698b4f915dbfa42f0ef5c8b8815f9`
- Remote file: `tinygsm/mdlm.ckpt`
- Local file: `tinygsm/mdlm.ckpt`
- URL: https://huggingface.co/jdeschena/s-flm/blob/main/tinygsm/mdlm.ckpt
- Bytes: `2688828376` (2.504 GiB)
- Model parameters: `167930402` (about 0.168B; counted from `state_dict` tensor sizes)
- SHA256 / LFS oid: `251b4c935424622c13d75712cfefef0cae6829ad7bab6b712e009fc372bf1583`
- Tokenizer: `HuggingFaceTB/SmolLM-135M`

Important: this is the TinyGSM MDLM baseline checkpoint, not the LLaDA-8B-Instruct
main model described in the experiment plan. It is suitable for small-scale pipeline
debugging and baseline comparison. The checkpoint repository does not include tokenizer
files, so the SmolLM-135M tokenizer must be loaded separately.

Model loading/sampling code is provided by the companion repository:

https://github.com/jdeschena/s-flm

Re-run the idempotent chunked downloader with:

```powershell
.\scripts\download_model.ps1 -ProxyUrl http://127.0.0.1:7897
```
