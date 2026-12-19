FROM python:3.14.0-slim
WORKDIR niches
ENV PYTHONDONTWRITEBYTECODE=1
COPY code/requirements.txt code/review-requirements.txt code/
RUN python -m pip install --no-cache-dir -r code/requirements.txt -r code/review-requirements.txt
COPY code code
COPY evidence evidence
COPY dataset_urls.txt claim_to_code.json verification_report.json integrity_manifest.json README.md LICENSE ./
ENV PYTHONPATH=code
RUN python -m pytest -q code/checks
CMD ["python", "-m", "rv_niches.study", "--help"]
