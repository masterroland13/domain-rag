"""采集 IETF RFC 纯文本，作为 network 领域的主语料。

为什么选 RFC：
1. 完全公开、可直链下载、无版权风险；
2. 天然含"废弃/更新"元数据（Obsoletes / Updates / Obsoleted by），
   这套元数据正好是「版本冲突」陷阱的真实来源，不需要伪造；
3. 技术要求术语密集、同名异义多（Agent / Proxy / Timeout / Retry / Routing），
   是检验混合检索与领域路由的理想语料。

用法：
    uv run python scripts/fetch_rfc.py                # 全量采集（已存在则跳过）
    uv run python scripts/fetch_rfc.py --limit 10     # 只采 10 篇先试水
    uv run python scripts/fetch_rfc.py --force        # 强制重新下载
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    RAW_ROOT,
    fetch_bytes,
    human_size,
    save_if_new,
    sha256_bytes,
    write_json,
)

RFC_BASE = "https://www.rfc-editor.org/rfc/rfc{n}.txt"
OUT_DIR = RAW_ROOT / "network" / "rfc"
INDEX_PATH = OUT_DIR / "_index.json"


@dataclass(frozen=True)
class RfcItem:
    number: int
    title: str
    topic: str


# 只收录确实存在的 RFC 编号；主题分组用于后续按领域过滤与语料构成分析。
RFC_CATALOG: tuple[RfcItem, ...] = (
    # ---- 传输层与 TCP 演进（含多组「废弃 → 现行」，是版本冲突陷阱的核心）----
    RfcItem(768, "User Datagram Protocol", "transport"),
    RfcItem(793, "Transmission Control Protocol", "tcp"),
    RfcItem(9293, "TCP (obsoletes 793)", "tcp"),
    RfcItem(1122, "Requirements for Internet Hosts", "tcp"),
    RfcItem(1191, "Path MTU Discovery", "tcp"),
    RfcItem(2018, "TCP Selective Acknowledgment", "tcp"),
    RfcItem(2581, "TCP Congestion Control", "tcp"),
    RfcItem(5681, "TCP Congestion Control (obsoletes 2581)", "tcp"),
    RfcItem(3168, "Explicit Congestion Notification", "tcp"),
    RfcItem(6298, "Computing TCP's Retransmission Timer", "tcp"),
    RfcItem(7323, "TCP Extensions for High Performance", "tcp"),
    RfcItem(9000, "QUIC: A UDP-Based Multiplexed Transport", "transport"),
    RfcItem(3550, "RTP: A Transport Protocol for Real-Time Applications", "transport"),
    # ---- 网络层与地址 ----
    RfcItem(791, "Internet Protocol", "ip"),
    RfcItem(792, "Internet Control Message Protocol", "ip"),
    RfcItem(826, "ARP", "ip"),
    RfcItem(8200, "Internet Protocol, Version 6", "ip"),
    RfcItem(4291, "IPv6 Addressing Architecture", "ip"),
    RfcItem(1918, "Address Allocation for Private Internets", "ip"),
    RfcItem(3022, "Traditional IP NAT", "nat"),
    # ---- 路由 ----
    RfcItem(4271, "BGP-4", "routing"),
    RfcItem(2328, "OSPF Version 2", "routing"),
    RfcItem(2453, "OSPF Version 2 (obsoletes 2178)", "routing"),
    RfcItem(1058, "Routing Information Protocol", "routing"),
    # ---- 应用层：HTTP 家族（2616 → 7230 → 9110 的三代演进）----
    RfcItem(1945, "HTTP/1.0", "http"),
    RfcItem(2616, "HTTP/1.1 (obsoleted by 7230-7235)", "http"),
    RfcItem(7230, "HTTP/1.1 Message Syntax (obsoleted by 9112)", "http"),
    RfcItem(7231, "HTTP/1.1 Semantics (obsoleted by 9110)", "http"),
    RfcItem(7232, "HTTP Conditional Requests (obsoleted by 9110)", "http"),
    RfcItem(7234, "HTTP Caching (obsoleted by 9111)", "http"),
    RfcItem(9110, "HTTP Semantics", "http"),
    RfcItem(9111, "HTTP Caching", "http"),
    RfcItem(9112, "HTTP/1.1", "http"),
    RfcItem(7540, "HTTP/2", "http"),
    RfcItem(9113, "HTTP/2 (obsoletes 7540)", "http"),
    RfcItem(7541, "HPACK: Header Compression for HTTP/2", "http"),
    RfcItem(6265, "HTTP State Management Mechanism (Cookies)", "http"),
    # ---- TLS ----
    RfcItem(5246, "TLS 1.2 (obsoleted by 8446)", "tls"),
    RfcItem(8446, "TLS 1.3", "tls"),
    RfcItem(8448, "Implementing TLS 1.3", "tls"),
    # ---- DNS ----
    RfcItem(1034, "Domain Names: Concepts and Facilities", "dns"),
    RfcItem(1035, "Domain Names: Implementation and Specification", "dns"),
    RfcItem(6891, "DNS Extension Mechanisms (EDNS0)", "dns"),
    # ---- 网络管理与 SNMP（"Agent" 同名异义的另一半来源）----
    RfcItem(1157, "SNMPv1", "snmp"),
    RfcItem(3411, "SNMPv3 Applications", "snmp"),
    RfcItem(3412, "SNMPv3 Message Processing", "snmp"),
    RfcItem(3414, "SNMPv3 User-based Security Model", "snmp"),
    RfcItem(3416, "SNMPv2 Transport Mappings", "snmp"),
    RfcItem(3418, "SNMP MIB for SNMPv2", "snmp"),
    RfcItem(1213, "SNMP MIB-II", "snmp"),
    # ---- 认证与授权（"Token" 同名异义的另一半来源）----
    RfcItem(6749, "OAuth 2.0 Authorization Framework", "auth"),
    RfcItem(6750, "OAuth 2.0 Bearer Token Usage", "auth"),
    RfcItem(7519, "JSON Web Token (JWT)", "auth"),
    RfcItem(8441, "Bootstrapping WebSockets with HTTP/2", "auth"),
    # ---- 流量控制与负载（"Throttle / Rate Limit" 语料）----
    RfcItem(2697, "A One-way Delay Metric for IPPM", "ops"),
    RfcItem(2698, "A One-way Packet Loss Metric for IPPM", "ops"),
    RfcItem(2330, "Framework for IP Performance Metrics", "ops"),
    RfcItem(6455, "The WebSocket Protocol", "http"),
)

cli = typer.Typer(add_completion=False, help="采集 IETF RFC 纯文本语料")


@cli.command()
def main(
    limit: int = typer.Option(0, help="最多下载多少篇，0 表示全部"),
    force: bool = typer.Option(False, "--force", help="已存在也重新下载"),
    delay: float = typer.Option(0.4, help="每次请求之间的间隔秒数（对 rfc-editor 保持礼貌）"),
    topic: str = typer.Option("", help="只采某个主题，如 tcp / http / snmp"),
) -> None:
    items = [i for i in RFC_CATALOG if not topic or i.topic == topic]
    if limit > 0:
        items = items[:limit]
    if not items:
        typer.echo("没有匹配的 RFC")
        raise typer.Exit(code=1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict] = {}
    stats = {"written": 0, "cached": 0, "empty": 0, "failed": 0}
    total_bytes = 0

    with httpx.Client(
        timeout=45.0, follow_redirects=True, headers={"User-Agent": "domain-rag-corpus-bot/0.1"}
    ) as client:
        for n, item in enumerate(items, 1):
            url = RFC_BASE.format(n=item.number)
            path = OUT_DIR / f"rfc{item.number}.txt"
            try:
                data = fetch_bytes(url, client=client)
            except Exception as exc:
                stats["failed"] += 1
                typer.echo(f"[{n:>3}/{len(items)}] FAIL rfc{item.number}  {exc}")
                index[f"rfc{item.number}"] = {
                    "number": item.number,
                    "title": item.title,
                    "topic": item.topic,
                    "status": "failed",
                }
                continue

            status, changed = save_if_new(path, data, force=force)
            stats[status] += 1
            total_bytes += len(data)
            index[f"rfc{item.number}"] = {
                "number": item.number,
                "title": item.title,
                "topic": item.topic,
                "status": status,
                "bytes": len(data),
                "sha256": sha256_bytes(data),
                "url": url,
                "path": str(path.relative_to(OUT_DIR.parents[2])),
            }
            flag = "OK  " if changed else "SKIP"
            typer.echo(
                f"[{n:>3}/{len(items)}] {flag} rfc{item.number:<5} "
                f"{item.topic:<9} {human_size(len(data)):>8}  {item.title}"
            )
            if delay > 0:
                time.sleep(delay)

    write_json(
        INDEX_PATH,
        {
            "source": "rfc-editor.org",
            "count": len(index),
            "stats": stats,
            "items": index,
        },
    )
    typer.echo(
        f"\n完成：写入 {stats['written']} / 跳过 {stats['cached']} / "
        f"失败 {stats['failed']} / 共 {human_size(total_bytes)}"
    )
    typer.echo(f"索引：{INDEX_PATH}")


if __name__ == "__main__":
    cli()
