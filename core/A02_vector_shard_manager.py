#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - MODUL TERAS SHARDING UPSTASH VECTOR (A02)
# LOKASI: /home/braderdin/studio-stock-engine/core/A02_vector_shard_manager.py
#
# RUJUKAN HAD AKAUN UPSTASH VECTOR (FREE TIER - SETIAP AKAUN):
# - Max Capacity       : ~140,000 rekod / akaun (~1,400,000 jumlah 10 akaun)
#                        (200M Vectors x Dimensions pada 1,536 dimensi)
# - Embedding Model    : Dense -> text-embedding-3-small (1,536 dimensions)
# - Max Daily Updates  : 10,000 updates / hari / akaun (100,000 / hari jumlah)
# - Max Daily Queries  : 10,000 queries / hari / akaun (100,000 / hari jumlah)
# - Throughput Limit   : 1,000 queries/saat & 1,000 updates/saat
# - Max Storage Size   : 1 GB / akaun (10 GB jumlah 10 akaun)
# - Monthly Bandwidth  : 50 GB / bulan / akaun (500 GB jumlah 10 akaun)
#
# FUNGSI MODUL:
# 1. Membaca kunci dari ENV (`VECTOR_MULTI_ACCOUNTS_JSON`) untuk GitHub Actions /
#    Cloud atau fallback automatik ke `.env.local` (`UPSTASH_VECTOR_001..010`).
# 2. Mengagihkan operasi upsert/fetch/delete secara sekata merentasi 10 akaun
#    menggunakan Deterministic SHA-256 Hash Sharding (tanpa .db dalam modul).
# 3. Menyokong Scatter-Gather Query serentak merentasi kesemua 10 akaun dan
#    memulangkan `account_index` (1..10) & `account_alias` (`vector-001..010`)
#    supaya engine pemanggil boleh merekod lokasi rekod ke dalam .db lokal.
# ==============================================================================

import concurrent.futures
import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"


class VectorShardManager:
    """Pengurus sharding stateless merentasi 10 akaun Upstash Vector REST."""

    def __init__(
        self,
        env_var_name: str = "VECTOR_MULTI_ACCOUNTS_JSON",
        env_local_path: Path = DEFAULT_ENV_LOCAL,
        timeout: float = 15.0,
    ) -> None:
        self.env_var_name = env_var_name
        self.env_local_path = env_local_path
        self.timeout = timeout
        self.accounts: List[Dict[str, Any]] = self._load_accounts()

    def _parse_env_local(self) -> Dict[str, str]:
        """Membaca pasangan kunci-nilai daripada fail .env.local."""
        env_vars: Dict[str, str] = {}
        if not self.env_local_path.exists():
            return env_vars

        with open(self.env_local_path, "r", encoding="utf-8", errors="ignore") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                key, val = line.split("=", 1)
                k_clean = key.strip()
                v_clean = val.strip()
                if len(v_clean) >= 2 and (
                    (v_clean.startswith('"') and v_clean.endswith('"'))
                    or (v_clean.startswith("'") and v_clean.endswith("'"))
                ):
                    v_clean = v_clean[1:-1]
                if k_clean:
                    env_vars[k_clean] = v_clean
        return env_vars

    def _load_accounts(self) -> List[Dict[str, Any]]:
        """Memuatkan senarai akaun dari ENV JSON (utama) atau .env.local (lokal)."""
        raw_json = os.environ.get(self.env_var_name, "").strip()
        if raw_json:
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, list):
                    valid_accounts: List[Dict[str, Any]] = []
                    for pos, item in enumerate(parsed, start=1):
                        if isinstance(item, dict) and item.get("url") and item.get("token"):
                            idx = int(item.get("index", pos))
                            alias = str(item.get("alias", f"vector-{idx:03d}"))
                            clean_url = str(item["url"]).rstrip("/")
                            host = urllib.parse.urlparse(clean_url).netloc
                            valid_accounts.append({
                                "index": idx,
                                "alias": alias,
                                "host": host,
                                "shard_label": f"{alias} ({host})" if host else alias,
                                "url": clean_url,
                                "token": str(item["token"]),
                            })
                    if valid_accounts:
                        return valid_accounts
            except json.JSONDecodeError:
                pass

        env_data = self._parse_env_local()
        accounts: List[Dict[str, Any]] = []
        for idx in range(1, 11):
            for fmt in (f"{idx:03d}", f"{idx:02d}", f"{idx}"):
                url = env_data.get(f"UPSTASH_VECTOR_{fmt}_REST_URL", "").strip()
                token = env_data.get(f"UPSTASH_VECTOR_{fmt}_REST_TOKEN", "").strip()
                if url and token:
                    alias = f"vector-{idx:03d}"
                    clean_url = url.rstrip("/")
                    host = urllib.parse.urlparse(clean_url).netloc
                    accounts.append({
                        "index": len(accounts) + 1,
                        "alias": alias,
                        "host": host,
                        "shard_label": f"{alias} ({host})" if host else alias,
                        "url": clean_url,
                        "token": token,
                    })
                    break
        return accounts

    @property
    def total_accounts(self) -> int:
        return len(self.accounts)

    def get_shard_account(
        self,
        shard_key: str,
        force_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Memilih akaun Vector secara deterministik (SHA-256) atau melalui force_index."""
        if not self.accounts:
            raise RuntimeError("Tiada akaun Upstash Vector ditemui dalam ENV atau .env.local.")

        if force_index is not None:
            for acc in self.accounts:
                if acc["index"] == force_index:
                    return acc
            raise ValueError(f"Akaun Vector dengan index={force_index} tidak ditemui.")

        digest = hashlib.sha256(shard_key.encode("utf-8")).hexdigest()
        slot = int(digest, 16) % len(self.accounts)
        return self.accounts[slot]

    def _post_account(
        self,
        account: Dict[str, Any],
        endpoint: str,
        payload_obj: Any,
    ) -> Dict[str, Any]:
        """Menghantar permintaan POST ke endpoint Upstash Vector REST bagi satu akaun."""
        target_url = f"{account['url']}/{endpoint.lstrip('/')}"
        payload_bytes = json.dumps(payload_obj, ensure_ascii=False).encode("utf-8")

        req = urllib.request.Request(
            url=target_url,
            data=payload_bytes,
            headers={
                "Authorization": f"Bearer {account['token']}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_body = resp.read().decode("utf-8")
                parsed_body = json.loads(raw_body) if raw_body else {}
                if isinstance(parsed_body, dict) and "error" in parsed_body:
                    return {
                        "ok": False,
                        "account_index": account["index"],
                        "account_alias": account["alias"],
                        "account_host": account.get("host", ""),
                        "shard_label": account.get("shard_label", account["alias"]),
                        "data": None,
                        "error": str(parsed_body["error"]),
                    }
                result_val = parsed_body.get("result") if isinstance(parsed_body, dict) else parsed_body
                return {
                    "ok": True,
                    "account_index": account["index"],
                    "account_alias": account["alias"],
                    "account_host": account.get("host", ""),
                    "shard_label": account.get("shard_label", account["alias"]),
                    "data": result_val,
                    "error": None,
                }
        except urllib.error.HTTPError as e:
            err_detail = e.read().decode("utf-8", errors="ignore")
            return {
                "ok": False,
                "account_index": account["index"],
                "account_alias": account["alias"],
                "account_host": account.get("host", ""),
                "shard_label": account.get("shard_label", account["alias"]),
                "data": None,
                "error": f"HTTP {e.code}: {err_detail}",
            }
        except Exception as e:
            return {
                "ok": False,
                "account_index": account["index"],
                "account_alias": account["alias"],
                "account_host": account.get("host", ""),
                "shard_label": account.get("shard_label", account["alias"]),
                "data": None,
                "error": str(e),
            }

    def upsert_record(
        self,
        record_id: str,
        vector: Optional[Sequence[float]] = None,
        data_text: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        namespace: str = "",
        shard_key: Optional[str] = None,
        force_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Menyimpan/mengemaskini rekod vektor (sama ada vector float atau data_text hosted)."""
        if vector is None and not data_text:
            raise ValueError("Sama ada `vector` atau `data_text` mesti dibekalkan.")

        s_key = shard_key if shard_key is not None else record_id
        account = self.get_shard_account(shard_key=s_key, force_index=force_index)

        item: Dict[str, Any] = {"id": record_id}
        if vector is not None:
            item["vector"] = list(vector)
        if data_text is not None:
            item["data"] = data_text
        if metadata is not None:
            item["metadata"] = metadata

        endpoint = f"upsert-data/{namespace}" if (data_text is not None and vector is None and namespace) else (
            "upsert-data" if (data_text is not None and vector is None) else (
                f"upsert/{namespace}" if namespace else "upsert"
            )
        )
        return self._post_account(account=account, endpoint=endpoint, payload_obj=item)

    def fetch_record(
        self,
        record_id: str,
        include_vectors: bool = False,
        include_metadata: bool = True,
        namespace: str = "",
        shard_key: Optional[str] = None,
        force_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Mengambil rekod tertentu daripada shard berkaitan."""
        s_key = shard_key if shard_key is not None else record_id
        account = self.get_shard_account(shard_key=s_key, force_index=force_index)
        endpoint = f"fetch/{namespace}" if namespace else "fetch"
        payload = {
            "ids": [record_id],
            "includeVectors": include_vectors,
            "includeMetadata": include_metadata,
        }
        return self._post_account(account=account, endpoint=endpoint, payload_obj=payload)

    def delete_record(
        self,
        record_id: str,
        namespace: str = "",
        shard_key: Optional[str] = None,
        force_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Memadam rekod tertentu daripada shard berkaitan."""
        s_key = shard_key if shard_key is not None else record_id
        account = self.get_shard_account(shard_key=s_key, force_index=force_index)
        endpoint = f"delete/{namespace}" if namespace else "delete"
        return self._post_account(account=account, endpoint=endpoint, payload_obj={"ids": [record_id]})

    def query_scatter_gather(
        self,
        vector: Optional[Sequence[float]] = None,
        data_text: Optional[str] = None,
        top_k: int = 5,
        include_metadata: bool = True,
        include_vectors: bool = False,
        filter_str: Optional[str] = None,
        namespace: str = "",
    ) -> Dict[str, Any]:
        """Mencari kemiripan secara selari merentasi semua 10 akaun dan menggabungkan skor."""
        if vector is None and not data_text:
            raise ValueError("Sama ada `vector` atau `data_text` mesti dibekalkan.")
        if not self.accounts:
            raise RuntimeError("Tiada akaun Upstash Vector ditemui dalam ENV atau .env.local.")

        payload: Dict[str, Any] = {
            "topK": int(top_k),
            "includeMetadata": include_metadata,
            "includeVectors": include_vectors,
        }
        if vector is not None:
            payload["vector"] = list(vector)
            endpoint = f"query/{namespace}" if namespace else "query"
        else:
            payload["data"] = data_text
            endpoint = f"query-data/{namespace}" if namespace else "query-data"

        if filter_str:
            payload["filter"] = filter_str

        merged_matches: List[Dict[str, Any]] = []
        queried_indices: List[int] = []
        errors: List[Dict[str, Any]] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.accounts)) as executor:
            future_map = {
                executor.submit(self._post_account, acc, endpoint, payload): acc
                for acc in self.accounts
            }
            for future in concurrent.futures.as_completed(future_map):
                res = future.result()
                if res["ok"]:
                    queried_indices.append(res["account_index"])
                    matches = res["data"] if isinstance(res["data"], list) else []
                    for m in matches:
                        if isinstance(m, dict):
                            enriched = dict(m)
                            enriched["account_index"] = res["account_index"]
                            enriched["account_alias"] = res["account_alias"]
                            enriched["account_host"] = res.get("account_host", "")
                            enriched["shard_label"] = res.get("shard_label", res["account_alias"])
                            merged_matches.append(enriched)
                else:
                    errors.append({
                        "account_index": res["account_index"],
                        "account_alias": res["account_alias"],
                        "error": res["error"],
                    })

        merged_matches.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        top_matches = merged_matches[: int(top_k)]

        return {
            "ok": len(queried_indices) > 0,
            "queried_accounts": sorted(queried_indices),
            "matches": top_matches,
            "errors": errors if errors else None,
        }

    def info_all(self) -> List[Dict[str, Any]]:
        """Menyemak metadata/info kesemua akaun Vector yang dimuatkan."""
        results: List[Dict[str, Any]] = []
        for acc in self.accounts:
            results.append(self._post_account(account=acc, endpoint="info", payload_obj={}))
        return results


_DEFAULT_VECTOR_MANAGER: Optional[VectorShardManager] = None


def get_vector_manager() -> VectorShardManager:
    """Memulangkan instance singleton VectorShardManager untuk import pantas."""
    global _DEFAULT_VECTOR_MANAGER
    if _DEFAULT_VECTOR_MANAGER is None:
        _DEFAULT_VECTOR_MANAGER = VectorShardManager()
    return _DEFAULT_VECTOR_MANAGER


def vector_upsert(
    record_id: str,
    vector: Optional[Sequence[float]] = None,
    data_text: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    namespace: str = "",
    shard_key: Optional[str] = None,
    force_index: Optional[int] = None,
) -> Dict[str, Any]:
    return get_vector_manager().upsert_record(
        record_id=record_id,
        vector=vector,
        data_text=data_text,
        metadata=metadata,
        namespace=namespace,
        shard_key=shard_key,
        force_index=force_index,
    )


def vector_query_all(
    vector: Optional[Sequence[float]] = None,
    data_text: Optional[str] = None,
    top_k: int = 5,
    include_metadata: bool = True,
    filter_str: Optional[str] = None,
    namespace: str = "",
) -> Dict[str, Any]:
    return get_vector_manager().query_scatter_gather(
        vector=vector,
        data_text=data_text,
        top_k=top_k,
        include_metadata=include_metadata,
        filter_str=filter_str,
        namespace=namespace,
    )


def vector_fetch(
    record_id: str,
    include_vectors: bool = False,
    include_metadata: bool = True,
    namespace: str = "",
    shard_key: Optional[str] = None,
    force_index: Optional[int] = None,
) -> Dict[str, Any]:
    return get_vector_manager().fetch_record(
        record_id=record_id,
        include_vectors=include_vectors,
        include_metadata=include_metadata,
        namespace=namespace,
        shard_key=shard_key,
        force_index=force_index,
    )


def vector_delete(
    record_id: str,
    namespace: str = "",
    shard_key: Optional[str] = None,
    force_index: Optional[int] = None,
) -> Dict[str, Any]:
    return get_vector_manager().delete_record(
        record_id=record_id,
        namespace=namespace,
        shard_key=shard_key,
        force_index=force_index,
    )
