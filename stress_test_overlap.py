"""Benchmark B: 15-Task Hard Lexical-Overlap Stress Test.

Constructs 15 sequential tasks containing 5 deliberately overlapping domain pairs
(10 hard overlapping tasks + 5 additional distinct domains; 14 train / 8 held-out
test queries each = 210 train + 120 test = 330 unique texts, 0 exact overlap).

Compares across 3 seeds (42, 123, 999):
  - Phase 1 Cosine/Mahalanobis Routing (strictly using routing_slot_mask)
  - Phase 2 Contrastive Margin Routing (top-1 strict accuracy)
  - Phase 2 Contrastive Margin Routing + Top-2 Uncertainty Fallback (recall / hit rate)

Saves results_phase2_overlap.json and enforces Gate 5:
  Phase 2 >= 95.0% task-free routing accuracy across all 15 tasks AND strictly
  beats Phase 1 routing on the 5 overlapping pairs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from backbone import LlamaServerSparkBackbone
from gen_oscms import GenOSCMS, GenOSCMSConfig, MemoryCapsule


ROOT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = ROOT_DIR / "results_phase2_overlap.json"
SEEDS = [42, 123, 999]
OVERLAP_PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]


@dataclass(frozen=True)
class OverlapTask:
    task_id: int
    name: str
    is_overlapping: bool
    train: tuple[str, ...]
    test: tuple[str, ...]


def build_15_task_stress_benchmark() -> list[OverlapTask]:
    tasks = [
        # ---------------- PAIR 1: Industrial Valve vs Orbital Bulkhead Valve ----------------
        OverlapTask(
            0, "Industrial Valve Maintenance", True,
            (
                "Steam manifold check-valve leaked past its PTFE seat after boiler pressure spiked to 18 bar.",
                "Recalibrate pneumatic actuator stroke on refinery gate valve GV-14 before flange bolt re-torque.",
                "Hydraulic relief valve chatter developed when pump discharge pressure exceeded 120 bar setpoint.",
                "Inspect ANSI Class 300 ball valve packing gland for weeping condensate along pipeline south.",
                "Replace worn elastomer diaphragm inside cooling-tower flow-control valve during plant turnaround.",
                "Needle valve stem seized under cyclic thermal load on factory compressor header line 3.",
                "Butterfly valve disc showed cavitation pitting downstream of centrifugal feedwater pump.",
                "Verify spring-loaded pressure safety valve pops cleanly within 2 percent of boiler MAWP.",
                "Globe valve throttling trim eroded from abrasive slurry passing across factory loop B.",
                "Hydrostatic leak test failed across bolted flange gasket on process isolation valve V-22.",
                "Install new positioner solenoid on electro-pneumatic control valve feeding heat exchanger 4.",
                "Flush sediment obstructing pilot-operated backpressure regulator valve in chilled water plant.",
                "Perform ultrasonic leak check on closed drain valve inside industrial turbine hall.",
                "Schedule preventative lubrication for manual gear-operated plug valve on chemical header.",
            ),
            (
                "Refinery check-valve failed to seal after downstream pressure surge rattled the flange joint.",
                "Adjust pneumatic valve actuator deadband to stop pressure oscillation on steam header line.",
                "Boiler safety relief valve wept condensate past its metal seat during hydrostatic testing.",
                "Cavitation damaged the control valve seat downstream of plant cooling manifold pump 2.",
                "Re-torque packing gland bolts on leaking industrial gate valve during scheduled shutdown.",
                "Flow-control globe valve stuck half-open under high differential pressure on turbine loop.",
                "Replace torn elastomeric seal inside factory hydraulic isolation valve assembly.",
                "Calibrate valve positioner loop against 4-20 mA controller signal for heat exchanger bypass.",
            ),
        ),
        OverlapTask(
            1, "Orbital Bulkhead Valves", True,
            (
                "EVA airlock bulkhead valve pressure dropped to 94 kPa inside station docking module node 2.",
                "Lock orbital hatch equalization valve before depressurizing crew transfer vestibule for spacewalk.",
                "Vacuum interlock check failed on cupola bulkhead seal valve during orbital leak audit.",
                "Spacesuit umbilical purge valve showed minor oxygen flow drift during airlock pre-breathe.",
                "Verify dual redundant bulkhead isolation valves seal tight against cabin vacuum exposure.",
                "Docking collar depressurization valve actuator responded slowly under microgravity cold soak.",
                "Capsule hatch pressure relief valve vented residual nitrogen into orbital service bay.",
                "Inspect Viton O-ring groove on crew airlock bulkhead valve prior to visiting-vehicle berthing.",
                "Orbital habitat sector 4 emergency bulkhead valve slammed shut on rapid pressure decay alarm.",
                "Test manual override crank for forward airlock vent valve during station emergency drill.",
                "Thermal expansion across sunlit truss skewed external docking ring relief valve seating.",
                "Sensor telemetry flagged differential pressure leak across aft hatch equalization check-valve.",
                "Clear frozen moisture film from spacecraft waste-water dump valve facing deep-space vacuum.",
                "Recertify cabin repressurization valve manifold following EVA glovebox hatch cycling.",
            ),
            (
                "Station airlock bulkhead check-valve indicated slow pressure decay against external vacuum.",
                "Verify dual hatch seal valve interlocks closed prior to crew spacewalk depressurization.",
                "Replace degraded O-ring seal inside orbital docking collar equalization valve assembly.",
                "EVA transfer tunnel relief valve actuator lagged during cold-side microgravity test.",
                "Cabin repressurization valve failed leak-rate check across spacecraft sector 3 bulkhead.",
                "Manual override lever checked on forward orbital hatch vent valve after pressure alarm.",
                "Oxygen purge flow-control valve drifted inside crew airlock pre-breathe manifold.",
                "Emergency pressure-decay sensor triggered bulkhead isolation valve closure on module B.",
            ),
        ),
        # ---------------- PAIR 2: Payment API v1 vs Payment API v2 ----------------
        OverlapTask(
            2, "Payment API v1", True,
            (
                "POST /v1/charges accepts form-encoded card_token and integer amount_cents with Basic Auth.",
                "Legacy Payment API v1 returns XML error body code=CARD_DECLINED on synchronous capture failure.",
                "Issue partial refund via POST /v1/charges/{id}/refunds passing legacy param refund_amt.",
                "Payment API v1 webhook event charge.succeeded delivers HMAC-MD5 signed form fields.",
                "Retrieve settled transaction batch with GET /v1/settlements?date=YYYYMMDD in Payment API v1.",
                "Create recurring billing card profile using /v1/customers/{cid}/cards legacy token endpoint.",
                "Payment API v1 uses synchronous two-step auth_only=true flag followed by /v1/captures.",
                "Error code ERR_104 in Payment API v1 indicates duplicate non-idempotent charge submission.",
                "Verify merchant signature header X-PayV1-Sig computed over raw URL-encoded POST payload.",
                "Pagination in Payment API v1 GET /v1/charges relies on integer offset and limit query args.",
                "Dispute evidence upload in Payment API v1 posts multipart binary to /v1/disputes/{id}/doc.",
                "Legacy API v1 currency parameter expects lowercase three-letter code in param curr_code.",
                "Void unsettled authorization on Payment API v1 using DELETE /v1/charges/{id}/hold.",
                "Rate-limit response in Payment API v1 returns HTTP 503 with plain-text Retry-Seconds.",
            ),
            (
                "Send form-encoded card_token to POST /v1/charges to authorize a legacy synchronous payment.",
                "How do I validate the X-PayV1-Sig HMAC-MD5 webhook header on a charge.succeeded callback?",
                "Call /v1/charges/{id}/refunds with refund_amt to process a partial refund in API v1.",
                "API v1 pagination on GET /v1/charges uses offset and limit parameters with XML errors.",
                "What triggers ERR_104 duplicate charge failure in legacy Payment API v1 endpoints?",
                "Release an unsettled auth_only hold via DELETE /v1/charges/{id}/hold in Payment API v1.",
                "Upload dispute proof files via multipart POST /v1/disputes/{id}/doc for API v1.",
                "Query daily payout status from GET /v1/settlements using curr_code in API v1.",
            ),
        ),
        OverlapTask(
            3, "Payment API v2", True,
            (
                "POST /v2/payment_intents accepts JSON payload with amount_minor, currency, and Idempotency-Key.",
                "Payment API v2 handles SCA 3DS2 step-up asynchronously returning status requires_action.",
                "Issue partial refund via POST /v2/refunds JSON body referencing payment_intent_id.",
                "Payment API v2 webhook event intent.settled signs raw JSON body with Ed25519 header.",
                "Cursor-paginated GET /v2/ledger_entries?cursor=tok replaces offset paging in Payment API v2.",
                "Confirm off-session mandate using POST /v2/payment_intents/{id}/confirm with payment_method_id.",
                "GraphQL mutation createPaymentIntent exposes typed union errors in Payment API v2 schema.",
                "Header Idempotency-Key prevents double charges for 24 hours on retried Payment API v2 calls.",
                "RFC 7807 problem+json error response returns structured type URI in Payment API v2.",
                "Attach asynchronous dispute pack URI via PATCH /v2/disputes/{id} in Payment API v2.",
                "Webhook retry schedule uses exponential jitter over 72 hours for v2 event delivery.",
                "Payment API v2 requires OAuth2 Bearer JWT scoped to payments:write instead of Basic Auth.",
                "Cancel pending checkout intent using POST /v2/payment_intents/{id}/cancel before capture.",
                "Rate-limit response in Payment API v2 returns HTTP 429 with standard Retry-After header.",
            ),
            (
                "Submit JSON amount_minor with Idempotency-Key header to POST /v2/payment_intents.",
                "Verify the Ed25519 webhook signature header on asynchronous intent.settled event in v2.",
                "Refund a payment in API v2 using POST /v2/refunds with payment_intent_id JSON body.",
                "Why does Payment API v2 return status requires_action during SCA 3DS2 authentication?",
                "Use cursor-based pagination on GET /v2/ledger_entries instead of offsets in API v2.",
                "Abort an uncaptured checkout via POST /v2/payment_intents/{id}/cancel with Bearer JWT.",
                "Handle RFC 7807 problem+json errors and HTTP 429 Retry-After headers in API v2.",
                "Update chargeback evidence URI with PATCH /v2/disputes/{id} on Payment API v2.",
            ),
        ),
        # ---------------- PAIR 3: Linux Network Firewall vs Cloud VPC Firewall ----------------
        OverlapTask(
            4, "Linux Network Firewall", True,
            (
                "Add nftables rule dropping spoofed ingress TCP packets on host interface eth0 in kernel inet table.",
                "Flush stale iptables FORWARD chain NAT rules causing asymmetric container routing on bare-metal host.",
                "Inspect netfilter conntrack table exhaustion via /proc/sys/net/netfilter/nf_conntrack_max.",
                "Populate ipset hash:net blocklist to drop abusive CIDR ingress ranges with minimal CPU overhead.",
                "Persist Debian firewalld zone port openings across reboot using firewall-cmd --permanent --reload.",
                "Enable rp_filter strict reverse-path validation in sysctl to drop forged source IP packets.",
                "Log rejected outbound UDP port 53 egress probes using iptables LOG target prefix FW_DROP.",
                "Configure eBPF XDP drop hook on NIC ens3f0 to mitigate SYN flood before sk_buff allocation.",
                "Debug MASQUERADE SNAT translation mismatch on Linux host docker0 bridge interface.",
                "Allow established loopback and ICMP echo-request traffic inside host INPUT nftables chain.",
                "Set nf_conntrack_tcp_timeout_established lower on high-churn Linux NAT gateway server.",
                "Audit live netfilter hook priority ordering with nft list ruleset on CentOS router box.",
                "Rate-limit inbound SSH port 22 brute-force connections using iptables recent module hitcount.",
                "Verify kernel forwarding bit net.ipv4.ip_forward=1 is active on Linux perimeter bastion.",
            ),
            (
                "Drop abusive CIDR ingress traffic on host NIC eth0 using ipset and iptables rules.",
                "Fix exhausted netfilter conntrack entries blocking new outbound TCP sessions on Linux server.",
                "Persist port 443 ingress allowance inside nftables inet filter INPUT chain across reboot.",
                "Trace dropped container packets traversing Linux kernel FORWARD and POSTROUTING NAT chains.",
                "Enable sysctl rp_filter and eBPF XDP SYN-flood filtering on bare-metal Linux router.",
                "Throttle repeated SSH port 22 ingress attempts via iptables recent module on host.",
                "Audit MASQUERADE egress translation rules attached to docker0 bridge using nft list ruleset.",
                "Log blocked outbound port 25 egress traffic from Linux workload using iptables LOG prefix.",
            ),
        ),
        OverlapTask(
            5, "Cloud VPC Firewall", True,
            (
                "Attach stateful AWS security group permitting ingress TCP 443 from ALB security group ID sg-0a1b.",
                "Add stateless VPC subnet NACL rule number 110 denying inbound CIDR 198.51.100.0/24 explicitly.",
                "Configure ephemeral return port range 1024-65535 egress rule on stateless Cloud VPC NACL.",
                "Audit Transit Gateway route table propagating private subnet CIDRs across multi-account VPC peering.",
                "Inspect VPC Flow Logs record action=REJECT for blocked cross-AZ ENI east-west traffic.",
                "Create Azure NSG priority-200 rule blocking outbound internet egress from database subnet.",
                "Bind GCP hierarchical VPC firewall policy tag allow-health-check from 35.191.0.0/16.",
                "Route private subnet egress through managed Cloud NAT gateway with static Elastic IP pool.",
                "Enforce AWS Network Firewall Suricata domain-list rule blocking unauthorized TLS SNI egress.",
                "Check PrivateLink VPC endpoint policy allowing S3 bucket access without internet gateway hop.",
                "Remember cloud security groups are strictly allow-only stateful filters bound to instance ENIs.",
                "Detect conflicting deny-all NACL precedence blocking ephemeral replies on public cloud subnet.",
                "Automate Terraform drift checks on managed VPC firewall rule-groups across landing-zone accounts.",
                "Scope IAM permissions restricting developers from opening 0.0.0.0/0 ingress in cloud security groups.",
            ),
            (
                "Block abusive CIDR ingress explicitly using a stateless subnet NACL deny rule in Cloud VPC.",
                "Allow ephemeral TCP return ports on outbound NACL egress so stateful security group traffic works.",
                "Diagnose rejected ENI packets between private subnets by querying Cloud VPC Flow Logs.",
                "Permit port 443 ingress strictly from load-balancer security group sg-99f inside AWS VPC.",
                "Inspect Transit Gateway route propagation blocking cross-VPC private subnet egress.",
                "Configure GCP VPC firewall tag permitting cloud health-check probes from 130.211.0.0/22.",
                "Restrict outbound database subnet egress through managed NAT gateway and Suricata domain list.",
                "Prevent 0.0.0.0/0 SSH port 22 ingress drift across Terraform-managed security groups.",
            ),
        ),
        # ---------------- PAIR 4: SQL Query Optimization vs NoSQL Index Tuning ----------------
        OverlapTask(
            6, "SQL Query Optimization", True,
            (
                "Run EXPLAIN (ANALYZE, BUFFERS) in PostgreSQL to spot sequential table scans spilling hash joins.",
                "Add covering composite B-tree index (tenant_id, created_at DESC) INCLUDE (status) for index-only scan.",
                "Replace correlated subquery with CTE window function ROW_NUMBER() OVER (PARTITION BY acct).",
                "Eliminate non-sargable predicate WHERE LOWER(email)=x by creating functional expression B-tree index.",
                "Tune VACUUM AUTOVACUUM threshold to clear MVCC dead tuples inflating PostgreSQL heap scan latency.",
                "Switch nested-loop join to hash join after updating stale pg_statistic histograms via ANALYZE.",
                "Partition billion-row relational orders table by monthly range to trigger query planner pruning.",
                "Rewrite OFFSET 50000 pagination using keyset WHERE (ts, id) < (?, ?) to keep read latency flat.",
                "Create partial SQL index WHERE state='PENDING' to shrink write overhead and speed worker polling.",
                "Resolve foreign-key lock contention by indexing child join column inside InnoDB MySQL table.",
                "Increase work_mem cautiously so ORDER BY sort executes in RAM instead of temp disk files.",
                "Inspect MySQL slow-query log rows_examined ratio identifying missing leftmost composite prefix.",
                "Avoid SELECT * on wide relational rows so covering index lookups bypass heap page fetches.",
                "Use LATERAL JOIN with LIMIT 1 per parent row to optimize relational top-N-per-group queries.",
            ),
            (
                "EXPLAIN ANALYZE reveals sequential scan and disk hash-join spill on slow PostgreSQL query.",
                "Design a covering composite B-tree index with INCLUDE columns to achieve index-only read latency.",
                "Replace WHERE YEAR(created_at)=2026 non-sargable SQL predicate with indexed range bounds.",
                "Reduce read latency caused by MVCC dead-tuple bloat via aggressive PostgreSQL VACUUM tuning.",
                "Use keyset cursor WHERE clause instead of deep SQL OFFSET pagination on large relational table.",
                "Index foreign-key child column to eliminate slow nested-loop join scans in MySQL InnoDB.",
                "Add partial SQL index targeting only active rows to shrink B-tree maintenance overhead.",
                "Refresh stale planner histograms with ANALYZE so optimizer picks hash join over nested loop.",
            ),
        ),
        OverlapTask(
            7, "NoSQL Index Tuning", True,
            (
                "Fix DynamoDB hot-partition throttling by adding write-sharding suffix to high-cardinality partition key.",
                "Eliminate costly scatter-gather fan-out queries across Cassandra nodes by including clustering key.",
                "Tune RocksDB LSM-tree leveled compaction to stop read latency spikes from accumulated tombstones.",
                "Inspect MongoDB explain executionStats checking COLLSCAN vs IXSCAN on sharded collection.",
                "Right-size DynamoDB Global Secondary Index projection to KEYS_ONLY to cut write amplification.",
                "Prevent GSI eventual-consistency lag during bursty writes by provisioning adaptive write capacity.",
                "Configure TTL background expiration carefully so mass deletes do not saturate LSM tombstone scans.",
                "Design single-table NoSQL composite sort key SK='ORDER#2026#' enabling prefix Query without Scan.",
                "Avoid unbounded wide-row partitions in Cassandra exceeding 100 MB compaction memory threshold.",
                "Add sparse MongoDB secondary index matching optional document field to reduce RAM working set.",
                "Balance Couchbase shard vBuckets evenly after cluster rebalance reduced key distribution skew.",
                "Replace multi-shard Scan with denormalized materialized lookup document in key-value store.",
                "Tune Bloom filter bits-per-key on SSTable blocks to skip unnecessary disk reads for missing keys.",
                "Check ScyllaDB partition tombstone warning threshold slowing range-scan queries on time-series CF.",
            ),
            (
                "Eliminate DynamoDB hot-partition write throttling by redistributing skewed partition keys.",
                "Slow Cassandra range query scans caused by heavy LSM tombstone buildup after bulk TTL deletes.",
                "Reduce MongoDB sharded collection read latency by converting COLLSCAN into targeted IXSCAN.",
                "Cut NoSQL write amplification by narrowing Global Secondary Index projections to KEYS_ONLY.",
                "Prevent cross-shard scatter-gather scans by aligning query filters with composite sort key prefix.",
                "Increase SSTable Bloom filter bits-per-key to speed negative lookups inside RocksDB storage.",
                "Split wide-row NoSQL partition exceeding 100 MB before compaction stalls node memory.",
                "Monitor GSI replication lag and rebalance skewed shard key buckets during traffic spike.",
            ),
        ),
        # ---------------- PAIR 5: Medical Triage Protocol A vs Emergency Field Protocol B ----------------
        OverlapTask(
            8, "Medical Triage Protocol A", True,
            (
                "Hospital ED ESI-1 triage immediately assigns trauma resuscitation bay for compromised airway.",
                "Order stat 12-lead ECG and high-sensitivity lab troponin for chest-pain patient in ESI-2 slot.",
                "Verify hospital triage vitals monitor shows SpO2, systolic BP, and continuous telemetry waveform.",
                "Assign ED ESI-3 priority when stable abdominal pain patient needs two hospital resources like CT and IV.",
                "Page in-house ICU intensivist before transferring intubated septic-shock patient from emergency room.",
                "Check EHR allergy reconciliation and baseline creatinine prior to IV contrast radiology order.",
                "Document Glasgow Coma Scale and bedside point-of-care lactate inside hospital triage nursing chart.",
                "Route ESI-5 minor laceration patient to ED fast-track clinic preserving acute cardiac telemetry beds.",
                "Initiate hospital sepsis bundle drawing two blood cultures before administering empiric IV antibiotics.",
                "Confirm blood-bank crossmatch compatibility tag prior to transfusing packed red cells inside ED.",
                "Alert inpatient stroke team and CT angiography suite for abrupt focal weakness within thrombolysis window.",
                "Reassess waiting-room ESI-3 pediatric fever patient vitals every 30 minutes per hospital policy.",
                "Review arterial blood gas pH and PaCO2 values to guide inpatient BiPAP escalation decisions.",
                "Coordinate pharmacist bedside dosing check for pediatric weight-based IV epinephrine infusion.",
            ),
            (
                "Assign ESI-2 hospital emergency bay and stat troponin lab panel for acute chest-pain patient.",
                "Check continuous ED telemetry vitals monitor and blood-bank crossmatch prior to transfusion.",
                "Escalate septic-shock patient with rising bedside lactate directly from ED triage to ICU team.",
                "Verify EHR allergy history and renal creatinine before ordering contrast CT scan in hospital.",
                "Direct low-acuity ESI-5 sprain case to hospital fast-track desk so acute beds remain open.",
                "Draw two hospital blood cultures and launch inpatient sepsis antibiotic bundle from ED triage.",
                "Page in-house stroke neurology and reserve CT suite after acute facial droop arrival.",
                "Re-check waiting-room patient temperature and pulse oximetry every half hour per ED protocol.",
            ),
        ),
        OverlapTask(
            9, "Emergency Field Protocol B", True,
            (
                "Mass-casualty START triage marks walking wounded victims with GREEN field tag near collection point.",
                "Apply high-tight windlass tourniquet immediately on arterial limb bleeding before moving casualty.",
                "Tag unresponsive victim with absent breathing after two airway-opening maneuvers as BLACK expectant.",
                "Assign RED immediate evacuation tag when radial pulse is absent or capillary refill exceeds 2 seconds.",
                "Radio incident command net reporting casualty count, landing-zone coordinates, and ambulance ETA.",
                "Place field needle chest decompression for tension pneumothorax during roadside extrication.",
                "Use YELLOW delayed tag for alert fracture casualty able to breathe under 30 breaths per minute.",
                "Stage stabilized stretchers upwind at casualty collection point awaiting helicopter medevac lift.",
                "Wrap open sucking chest wound with vented occlusive field dressing during mass-casualty response.",
                "Maintain spine immobilization backboard and collar while extricating driver from overturned bus.",
                "Execute rapid 30-second MARCH field survey controlling massive hemorrhage and airway patency.",
                "Distribute triage wristbands and grease-pencil tourniquet application time directly on forehead.",
                "Keep tactical radio channel concise when requesting additional ALS field transport units.",
                "Prioritize rapid litter carry evacuation from collapsed building hot-zone to warm triage tarp.",
            ),
            (
                "Apply windlass tourniquet for severe arterial bleeding and record time before tagging casualty RED.",
                "Under mass-casualty START triage, move walking injured victims toward GREEN collection tarp.",
                "Victim fails to breathe spontaneously after jaw-thrust airway maneuver; assign BLACK field tag.",
                "Radio field incident command with total RED/YELLOW patient counts and helicopter LZ marker.",
                "Seal penetrating chest trauma using vented occlusive dressing during roadside bus extrication.",
                "Capillary refill exceeds two seconds and radial pulse absent; prioritize immediate field evacuation.",
                "Assign YELLOW delayed evacuation tag to stable fracture patient with respiratory rate below 30.",
                "Stage spinal-boarded casualties at warm-zone tarp awaiting ambulance convoy dispatch.",
            ),
        ),
        # ---------------- 5 Additional Distinct Sequential Tasks (T10..T14) ----------------
        OverlapTask(
            10, "Kubernetes Pod Scheduling", False,
            (
                "Configure nodeAffinity requiredDuringSchedulingIgnoredDuringExecution targeting gpu=a100 labels.",
                "Add toleration matching taint dedicated=ml:NoSchedule so training pods schedule cleanly.",
                "Set PodDisruptionBudget minAvailable=2 preventing voluntary evictions from breaking quorum.",
                "Tune topologySpreadConstraints maxSkew=1 across availability zones for stateless replicas.",
                "Fix Pending pod event showing Insufficient cpu requests after HPA autoscaler scaled deployment.",
                "Enable podAntiAffinity so cache replicas never co-locate onto the same worker node.",
                "Adjust PriorityClass system-cluster-critical to preempt low-priority batch CronJob pods.",
                "Inspect kube-scheduler predicate logs revealing unbound PersistentVolumeClaim zone mismatch.",
                "Add initContainer wait step before main app mounts projected service-account token volume.",
                "Right-size container memory limits preventing Linux cgroup OOMKilled exit code 137 restarts.",
                "Configure VerticalPodAutoscaler recommendation mode auditing over-provisioned Go workers.",
                "Bind RuntimeClass gvisor onto untrusted sandbox workloads running inside shared tenant nodepool.",
                "Check DaemonSet tolerations so log collector agent starts on tainted control-plane nodes.",
                "Use cordon and drain --ignore-daemonsets during rolling worker AMI upgrades.",
            ),
            (
                "Why is a Kubernetes pod stuck Pending with Insufficient memory and node taint mismatch?",
                "Define podAntiAffinity and topologySpreadConstraints keeping replicas spread across zones.",
                "Create PodDisruptionBudget protecting StatefulSet quorum during rolling node drain.",
                "Add toleration key=gpu effect=NoSchedule allowing batch jobs onto reserved worker nodes.",
                "Diagnose cgroup OOMKilled exit code 137 and adjust Deployment resource requests.",
                "Ensure DaemonSet monitoring agent lands on tainted Kubernetes control-plane hosts.",
                "Resolve unbound PVC zone mismatch surfaced in kube-scheduler FailedScheduling events.",
                "Apply higher PriorityClass so critical API pods preempt backfill worker jobs.",
            ),
        ),
        OverlapTask(
            11, "Cryptographic PKI Rotation", False,
            (
                "Generate ECDSA P-384 CSR with SAN DNS entries before requesting intermediate CA signature.",
                "Enable OCSP stapling on TLS terminator reducing client certificate revocation handshake latency.",
                "Cross-sign outgoing and incoming root CA certificates for a 30-day trust-store transition.",
                "Publish refreshed CRL bundle signed by offline HSM root key prior to nextUpdate expiration.",
                "Verify X.509 certificate chain builds cleanly to trusted anchor without missing intermediate.",
                "Automate ACME DNS-01 TXT challenge renewal for wildcard internal service domains.",
                "Rotate mTLS workload SPIFFE SVID certificates every 12 hours via local SDS agent.",
                "Audit key-usage extension verifying CA:TRUE flag stays absent on leaf server certificates.",
                "Archive retired CA public bundle inside pinning fallback store for legacy embedded clients.",
                "Test SHA-256 fingerprint mismatch alerting when staging certificate replaces prod leaf early.",
                "Enforce FIPS hardware wrapping of intermediate CA private key inside offline ceremony vault.",
                "Validate Certificate Transparency SCT timestamps embedded inside public EV leaf certs.",
                "Revoke compromised leaf certificate citing keyCompromise reason code in CRL registry.",
                "Check NotAfter clock-skew buffer preventing abrupt TLS outage across global edge nodes.",
            ),
            (
                "Issue an ECDSA P-384 CSR including Subject Alternative Names for intermediate CA signing.",
                "Configure OCSP stapling and refreshed CRL nextUpdate window before revocation check fails.",
                "Cross-sign old and new root CAs during seamless trust-anchor rollover window.",
                "Fix TLS handshake error caused by missing intermediate X.509 certificate in server chain.",
                "Automate short-lived SPIFFE mTLS leaf rotation via workload identity agent.",
                "Mark leaked leaf cert revoked with keyCompromise status inside CRL publisher.",
                "Verify ACME DNS-01 renewal succeeds for wildcard certificate ahead of NotAfter expiry.",
                "Confirm CA:FALSE basic constraint holds strictly on newly minted leaf certificates.",
            ),
        ),
        OverlapTask(
            12, "Maritime Channel Buoyage", False,
            (
                "Port-hand red lateral buoy remains on the vessel's left side when returning from open sea.",
                "Starboard green conical mark signals deep safe channel clearance to the right bow inbound.",
                "North cardinal buoy carries two black cones pointing upward warning safe water lies north.",
                "South cardinal mark displays twin downward cones and quick-flashing six-plus-long white light.",
                "Safe-water spherical red-and-white vertical striped buoy marks fairway midpoint approach.",
                "Isolated danger black-and-red horizontal banded beacon carries two black spheres vertically.",
                "Consult harbor tidal datum chart before crossing sandbar sill at low water springs.",
                "Verify COLREGs Rule 15 crossing vessel displaying green sidelight yields right-of-way.",
                "Yellow special mark with X topmark delineates submarine cable or spoil-ground perimeter.",
                "West cardinal buoy displays cone tips touching point-to-point with nine quick white flashes.",
                "Check IALA Region B red-right-returning convention entering North American coastal inlets.",
                "Record fixed white sector light arc keeping keel clear of charted granite reef ledges.",
                "Sound one prolonged foghorn blast every two minutes while making way in restricted visibility.",
                "Update Notice to Mariners corrections onto paper harbor chart after winter storm shifted shoal.",
            ),
            (
                "Keep the red lateral channel buoy to port when steering inward from sea under IALA Region A.",
                "Twin black cones pointing upward on a cardinal mark direct vessels toward navigable water north.",
                "Recognize isolated danger beacon by its black-red bands and stacked twin black spheres.",
                "Verify chart tidal datum depth before transiting harbor bar at low spring tide.",
                "Identify safe-water approach buoy sporting vertical red-and-white stripes on fairway axis.",
                "Interpret yellow X-topmark buoy marking submerged utility cable boundary near anchorage.",
                "Apply COLREGs crossing priority when approaching green starboard navigation sidelight.",
                "Confirm six-plus-long white flash rhythm identifies south cardinal shoal beacon at night.",
            ),
        ),
        OverlapTask(
            13, "Artisan Bakery Fermentation", False,
            (
                "Autolyse stone-milled bread flour and warm water 45 minutes before mixing salt and levain.",
                "Perform four coil folds spaced 30 minutes apart during bulk fermentation to develop gluten.",
                "Cold-retard shaped sourdough batards at 4 C for 16 hours to deepen lactic flavor and blister.",
                "Feed stiff rye starter 1:2:2 ratio when bakery ambient temperature drops below 20 C.",
                "Score chilled boule with curved razor lame at 30 degrees promoting clean oven spring ear.",
                "Inject heavy steam during the first 20 minutes of baking to gelatinize surface starch crust.",
                "Track dough aliquot jar marking 75 percent bulk rise before dividing and pre-shaping rounds.",
                "Target 78 percent hydration formula adjusting bassinage water slowly for high-protein wheat.",
                "Vent deck oven damper final 15 minutes releasing moisture so crumb cures crisp and dry.",
                "Balance wild yeast and acetic bacteria by fermenting cooler for tangier rye loaves.",
                "Dust linen banneton baskets with rice flour preventing wet high-hydration dough from sticking.",
                "Wait at least two hours cooling wire rack before slicing crumb so starch retrogrades cleanly.",
                "Calculate desired dough temperature balancing flour, room, and ice-water friction factor.",
                "Inspect open honeycomb crumb confirming fermentation peaked without over-proof collapse.",
            ),
            (
                "Rest flour and water in autolyse prior to kneading salt and active sourdough levain.",
                "Chill shaped sourdough loaves overnight at 4 C for tangy flavor and blistered crust.",
                "Slash proofed dough steeply with a razor lame so steam produces a pronounced oven spring ear.",
                "Use coil folds every half hour building gluten strength across 78 percent hydration dough.",
                "Add initial baking steam to gelatinize starch then vent oven damper to crisp the crust.",
                "Dust cane banneton with rice flour preventing sticky high-hydration batards from tearing.",
                "Stop bulk fermentation at 75 percent aliquot rise to avoid collapsing over-proofed crumb.",
                "Cool baked artisan loaf completely on rack before cutting to set gelatinized starch.",
            ),
        ),
        OverlapTask(
            14, "Optical Fiber Splicing", False,
            (
                "Clean single-mode fiber cladding with 99 percent isopropyl wipe before precision diamond cleaving.",
                "Target fusion arc splice loss under 0.03 dB using core-alignment microscope cameras.",
                "Inspect OTDR backscatter trace distinguishing fusion splice step loss from reflective connector.",
                "Use angled-physical-contact APC green ferrule polish lowering back-reflection return loss.",
                "Verify bend-radius limiter spool maintains minimum 30 mm coil inside fiber splice tray.",
                "Strip 250-micron acrylate buffer coating cleanly without nicking fragile 125-micron silica glass.",
                "Heat-shrink protective splice sleeve evenly inside oven cradle eliminating trapped air bubbles.",
                "Launch 1000-meter dead-zone pulse box ahead of OTDR sweep to inspect initial patch-panel link.",
                "Clean dust from LC-UPC mating ferrule using one-click lint-free optical cassette swab.",
                "Check dual-wavelength 1310 nm and 1550 nm attenuation detecting macro-bend pinching inside duct.",
                "Identify high-reflection Fresnel spike indicating air-gap mismatch or cracked ceramic ferrule.",
                "Calibrate fusion splicer arc power altitude setting compensating thinner ambient air pressure.",
                "Label loose-tube 12-fiber ribbon bundles strictly by TIA-598 color code inside closure dome.",
                "Verify optical power meter budget stays 3 dB above receiver sensitivity floor after splicing.",
            ),
            (
                "Cleave bare single-mode glass cleanly after alcohol wipe to keep fusion splice loss below 0.03 dB.",
                "Read OTDR trace at 1550 nm spotting macro-bend attenuation versus reflective connector spike.",
                "Choose green APC ferrule polish whenever low optical back-reflection return loss is required.",
                "Route coiled fiber pigtails gently inside splice tray honoring 30 mm minimum bend radius.",
                "Attach launch spool before OTDR testing to reveal near-end patch panel Fresnel reflection.",
                "Recalibrate fusion splicer arc current at high altitude before joining loose-tube ribbon.",
                "Bake heat-shrink sleeve across finished glass splice protecting joint from moisture ingress.",
                "Wipe LC-UPC ceramic ferrule using one-click optical cleaner to eliminate dust insertion loss.",
            ),
        ),
    ]

    # Audit zero exact overlap globally across all 15 tasks
    all_tr = [s.lower().strip() for t in tasks for s in t.train]
    all_te = [s.lower().strip() for t in tasks for s in t.test]
    assert len(set(all_tr)) == len(all_tr), "Duplicate train query in 15-task benchmark!"
    assert len(set(all_te)) == len(all_te), "Duplicate test query in 15-task benchmark!"
    assert not (set(all_tr) & set(all_te)), "Train/test exact overlap in 15-task benchmark!"
    return tasks


def _run_seed(
    tasks: list[OverlapTask],
    tr_embs: list[torch.Tensor],
    te_embs: list[torch.Tensor],
    cfg: GenOSCMSConfig,
    seed: int,
) -> dict[str, Any]:
    model = GenOSCMS(cfg, seed=seed)
    for t in tasks:
        caps = [
            MemoryCapsule(f"T{t.task_id}_C{j}", t.name, txt, txt)
            for j, txt in enumerate(t.train)
        ]
        model.add_bank(
            task_name=t.name,
            x_train=tr_embs[t.task_id],
            capsules=caps,
            capsule_keys=tr_embs[t.task_id],
            run_sleep_cycle=True,
        )

    assert model.verify_all_frozen_banks(), "Frozen bank checksum failed in 15-task stress test!"

    p1_hits, p2_hits, p2_top2_hits = 0, 0, 0
    p1_ov_hits, p2_ov_hits, p2_ov_top2_hits = 0, 0, 0
    total, ov_total = 0, 0
    per_task_p1, per_task_p2, per_task_p2_top2 = [], [], []
    pair_breakdown = []
    confusion_p1 = np.zeros((15, 15), dtype=int)
    confusion_p2 = np.zeros((15, 15), dtype=int)
    top2_triggers = 0

    for t in tasks:
        xt = te_embs[t.task_id]
        r1 = model.route_batch(xt, mode="phase1")
        r2 = model.route_batch(xt, mode="phase2")
        # Disable OOD rejection for closed-set 15-task routing comparison
        n = xt.shape[0]
        h1 = int((r1["top1_bank"] == t.task_id).sum().item())
        h2 = int((r2["top1_bank"] == t.task_id).sum().item())
        unc = r2["margin"] < cfg.uncertainty_delta
        top2_triggers += int(unc.sum().item())
        h2_t2 = int(
            (
                (r2["top1_bank"] == t.task_id)
                | (unc & (r2["top2_bank"] == t.task_id))
            ).sum().item()
        )
        for p in r1["top1_bank"].tolist():
            confusion_p1[t.task_id, p] += 1
        for p in r2["top1_bank"].tolist():
            confusion_p2[t.task_id, p] += 1

        p1_hits += h1
        p2_hits += h2
        p2_top2_hits += h2_t2
        total += n
        if t.is_overlapping:
            p1_ov_hits += h1
            p2_ov_hits += h2
            p2_ov_top2_hits += h2_t2
            ov_total += n
        per_task_p1.append(round(100.0 * h1 / n, 2))
        per_task_p2.append(round(100.0 * h2 / n, 2))
        per_task_p2_top2.append(round(100.0 * h2_t2 / n, 2))

    for a, b in OVERLAP_PAIRS:
        p1_pair = (per_task_p1[a] + per_task_p1[b]) / 2.0
        p2_pair = (per_task_p2[a] + per_task_p2[b]) / 2.0
        p2_t2_pair = (per_task_p2_top2[a] + per_task_p2_top2[b]) / 2.0
        pair_breakdown.append(
            {
                "pair": f"{tasks[a].name} vs {tasks[b].name}",
                "phase1_pct": round(p1_pair, 2),
                "phase2_top1_pct": round(p2_pair, 2),
                "phase2_top2_pct": round(p2_t2_pair, 2),
                "delta_pp": round(p2_pair - p1_pair, 2),
            }
        )

    return {
        "seed": seed,
        "phase1_all15_pct": round(100.0 * p1_hits / total, 2),
        "phase2_top1_all15_pct": round(100.0 * p2_hits / total, 2),
        "phase2_top2_all15_pct": round(100.0 * p2_top2_hits / total, 2),
        "phase1_overlap10_pct": round(100.0 * p1_ov_hits / ov_total, 2),
        "phase2_top1_overlap10_pct": round(100.0 * p2_ov_hits / ov_total, 2),
        "phase2_top2_overlap10_pct": round(100.0 * p2_ov_top2_hits / ov_total, 2),
        "top2_fallback_triggers": top2_triggers,
        "per_task_p1": per_task_p1,
        "per_task_p2": per_task_p2,
        "per_task_p2_top2": per_task_p2_top2,
        "pair_breakdown": pair_breakdown,
        "sleep_final": model.sleep_logs[-1] if model.sleep_logs else {},
        "all_frozen_intact": True,
        "p1_intra_pair_errors": int(sum(confusion_p1[a, b] + confusion_p1[b, a] for a, b in OVERLAP_PAIRS)),
        "p2_intra_pair_errors": int(sum(confusion_p2[a, b] + confusion_p2[b, a] for a, b in OVERLAP_PAIRS)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark B: 15-task lexical-overlap stress test.")
    parser.add_argument("--contrastive-weight", type=float, default=0.15)
    parser.add_argument("--margin", type=float, default=0.12)
    parser.add_argument("--sleep-epochs", type=int, default=80)
    parser.add_argument("--sleep-lr", type=float, default=0.005)
    parser.add_argument("--uncertainty-delta", type=float, default=0.025)
    parser.add_argument("--enable-ood-eval", action="store_true")
    args = parser.parse_args()

    tasks = build_15_task_stress_benchmark()
    print(f"15-task overlap stress benchmark audited: {len(tasks)} tasks, "
          f"{sum(len(t.train) for t in tasks)} train, {sum(len(t.test) for t in tasks)} test, 0 overlap.")

    bb = LlamaServerSparkBackbone(pooling="mean", n_ctx=512)
    try:
        print(f"Loaded {bb.model_id} (pooling=mean, RSS={bb.total_rss_mb():.0f} MB)")
        tr_embs: list[torch.Tensor] = []
        te_embs: list[torch.Tensor] = []
        t0 = time.perf_counter()
        for t in tasks:
            tr = bb.embed_texts(list(t.train), cache_tag=f"p2_ov_t{t.task_id:02d}_train")
            te = bb.embed_texts(list(t.test), cache_tag=f"p2_ov_t{t.task_id:02d}_test")
            tr_embs.append(torch.from_numpy(tr).float())
            te_embs.append(torch.from_numpy(te).float())
            if (t.task_id + 1) % 3 == 0:
                print(f"  Embedded/loaded {t.task_id + 1}/15 tasks ({time.perf_counter() - t0:.1f}s elapsed)")
        peak_rss = round(bb.total_rss_mb(), 1)
    finally:
        bb.close()

    # Check raw lexical-overlap pair cosine similarity!
    print("\n=== Intra-Pair Mean Cosine Similarity (Proving Hard Overlap) ===")
    pair_sims = []
    for a, b in OVERLAP_PAIRS:
        sim_ab = float((tr_embs[a] @ tr_embs[b].T).mean().item())
        pair_sims.append({"pair": f"T{a}-T{b}", "mean_cosine": round(sim_ab, 4)})
        print(f"  {tasks[a].name} vs {tasks[b].name}: cross-cosine = {sim_ab:.4f}")

    cfg = GenOSCMSConfig(
        hidden_size=tr_embs[0].shape[1],
        contrastive_weight=args.contrastive_weight,
        contrastive_margin=args.margin,
        sleep_epochs=args.sleep_epochs,
        sleep_lr=args.sleep_lr,
        uncertainty_delta=args.uncertainty_delta,
        enable_ood_gate=False,  # closed-set routing stress test across all 15 banks
    )

    print(f"\n=== Running 3-Seed 15-Task Stress Test ({SEEDS}) ===")
    runs = [_run_seed(tasks, tr_embs, te_embs, cfg, s) for s in SEEDS]
    for r in runs:
        print(
            f"  Seed {r['seed']}: P1={r['phase1_all15_pct']:.2f}% (ov={r['phase1_overlap10_pct']:.2f}%, pair_err={r['p1_intra_pair_errors']}) | "
            f"P2_top1={r['phase2_top1_all15_pct']:.2f}% (ov={r['phase2_top1_overlap10_pct']:.2f}%, pair_err={r['p2_intra_pair_errors']}) | "
            f"P2_top2={r['phase2_top2_all15_pct']:.2f}% (ov={r['phase2_top2_overlap10_pct']:.2f}%, trig={r['top2_fallback_triggers']})"
        )

    p1_all = float(np.mean([r["phase1_all15_pct"] for r in runs]))
    p2_all = float(np.mean([r["phase2_top1_all15_pct"] for r in runs]))
    p2_t2_all = float(np.mean([r["phase2_top2_all15_pct"] for r in runs]))
    p1_ov = float(np.mean([r["phase1_overlap10_pct"] for r in runs]))
    p2_ov = float(np.mean([r["phase2_top1_overlap10_pct"] for r in runs]))
    p2_t2_ov = float(np.mean([r["phase2_top2_overlap10_pct"] for r in runs]))

    mean_pairs = []
    for idx in range(len(OVERLAP_PAIRS)):
        mean_pairs.append(
            {
                "pair": runs[0]["pair_breakdown"][idx]["pair"],
                "phase1_pct": round(float(np.mean([r["pair_breakdown"][idx]["phase1_pct"] for r in runs])), 2),
                "phase2_top1_pct": round(float(np.mean([r["pair_breakdown"][idx]["phase2_top1_pct"] for r in runs])), 2),
                "phase2_top2_pct": round(float(np.mean([r["pair_breakdown"][idx]["phase2_top2_pct"] for r in runs])), 2),
                "delta_pp": round(float(np.mean([r["pair_breakdown"][idx]["delta_pp"] for r in runs])), 2),
            }
        )

    gate5_pass = (p2_all >= 95.0) and (p2_ov > p1_ov) and all(
        (r["phase2_top1_all15_pct"] >= 95.0) and (r["phase2_top1_overlap10_pct"] > r["phase1_overlap10_pct"])
        for r in runs
    )

    out = {
        "model_id": bb.model_id,
        "seeds": SEEDS,
        "peak_ram_mb": peak_rss,
        "config": cfg.__dict__,
        "pair_cross_cosines": pair_sims,
        "aggregate": {
            "phase1_all15_mean": round(p1_all, 2),
            "phase1_all15_std": round(float(np.std([r["phase1_all15_pct"] for r in runs])), 2),
            "phase2_top1_all15_mean": round(p2_all, 2),
            "phase2_top1_all15_std": round(float(np.std([r["phase2_top1_all15_pct"] for r in runs])), 2),
            "phase2_top2_all15_mean": round(p2_t2_all, 2),
            "phase1_overlap10_mean": round(p1_ov, 2),
            "phase2_top1_overlap10_mean": round(p2_ov, 2),
            "phase2_top2_overlap10_mean": round(p2_t2_ov, 2),
            "overlap_gain_pp": round(p2_ov - p1_ov, 2),
            "all15_gain_pp": round(p2_all - p1_all, 2),
        },
        "mean_pair_breakdown": mean_pairs,
        "per_seed": runs,
        "gate5": {
            "phase2_all15_mean": round(p2_all, 2),
            "phase2_overlap10_mean": round(p2_ov, 2),
            "phase1_overlap10_mean": round(p1_ov, 2),
            "strictly_beats_phase1_on_overlap": bool(p2_ov > p1_ov),
            "pass": bool(gate5_pass),
        },
    }
    RESULTS_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== Mean Pair Breakdown ===")
    for mp in mean_pairs:
        print(f"  {mp['pair']}: P1={mp['phase1_pct']:.2f}% | P2_top1={mp['phase2_top1_pct']:.2f}% ({mp['delta_pp']:+.2f} pp) | P2_top2={mp['phase2_top2_pct']:.2f}%")
    print(f"\n=== GATE 5 VERDICT: {'PASS' if gate5_pass else 'FAIL'} ===")
    print(f"  P1 all-15={p1_all:.2f}% (overlap-10={p1_ov:.2f}%)")
    print(f"  P2 top-1 all-15={p2_all:.2f}% (overlap-10={p2_ov:.2f}%, {p2_ov - p1_ov:+.2f} pp)")
    print(f"  P2 top-2 all-15={p2_t2_all:.2f}% (overlap-10={p2_t2_ov:.2f}%)")
    print(f"Saved {RESULTS_PATH}")
    sys.exit(0 if gate5_pass else 1)


if __name__ == "__main__":
    main()
