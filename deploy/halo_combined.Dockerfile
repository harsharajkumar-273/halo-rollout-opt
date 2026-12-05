
FROM public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 AS vllm
RUN mkdir -p /export && cp -a /usr/local/lib/python3.12/dist-packages /export/site \
 && VDIR=$(python3 -c "import importlib.util,os; print(os.path.dirname(importlib.util.find_spec('vllm').origin))") \
 && echo "vllm package at $VDIR" && rm -rf /export/site/vllm && cp -aL "$VDIR" /export/site/vllm \
 && find /export/site -maxdepth 1 -iname '__editable__*vllm*' -exec rm -rf {} + \
 && ls -la /export/site/vllm/_C*.so
FROM public.ecr.aws/whitecircle/halo:hopper-1.3.0
COPY --from=vllm /export/site /opt/vllm_site
RUN ls /opt/vllm_site/vllm/_C*.so
RUN test -f /opt/vllm_site/nvidia/nccl/lib/libnccl.so.2
# vLLM's OWN interpreter: a venv whose site-packages IS /opt/vllm_site, so the trainer's dist-packages (torch 2.11,
# its flash_attn build) are invisible to the server. Putting /opt/vllm_site first on PYTHONPATH was not enough:
# any module vLLM's image lacks (flash_attn_2_cuda) fell through to the trainer's build and crashed the engine.
RUN python3 -m venv --without-pip /opt/vllm_venv  && rm -rf /opt/vllm_venv/lib/python3.12/site-packages && ln -s /opt/vllm_site /opt/vllm_venv/lib/python3.12/site-packages  && /opt/vllm_venv/bin/python -c "import sys; bad=[p for p in sys.path if p.startswith('/usr/local/lib/python3.12/dist-packages')]; assert not bad, bad; import importlib.util as u; assert u.find_spec('flash_attn_2_cuda') is None; print('vllm venv isolated')"
COPY --from=vllm /opt/vllm_patches /opt/vllm_patches
COPY --from=vllm /opt/nccl_compat /opt/nccl_compat
RUN pip install -q "playwright==1.65.0" && python -m playwright install --with-deps chromium
