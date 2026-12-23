"""Reproducible 5-task sequential continual learning benchmark for Spark-X2.6-4B.

Tasks (5 distinct classes each = 25 unified global classes, task-free at inference):
  Task 0: General Knowledge & Reasoning Retention (anchor task)
  Task 1: Domain-Specific Technical Facts (proprietary HeliosGrid/BorealisDB runbooks)
  Task 2: Structured JSON / Tool-Call Routing Rules
  Task 3: Symbolic Logic & Math Classification Patterns
  Task 4: New Unseen API / Entity Mapping (v4 migration target namespaces)

Every train and test example is distinct (zero exact overlap). Evaluation for
OS-CMS and continual baselines is strictly task-free across all 25 classes.
Zero-shot base evaluation additionally provides each task's 5 valid label names
inside the prompt (giving zero-shot an advantage over task-free inference).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Example:
    task_id: int
    local_label: int
    global_label: int
    label_name: str
    text: str


@dataclass(frozen=True)
class TaskSpec:
    task_id: int
    name: str
    description: str
    label_names: tuple[str, ...]
    label_descriptions: tuple[str, ...]
    global_offset: int
    train: tuple[Example, ...]
    test: tuple[Example, ...]


def _build_task(
    task_id: int,
    name: str,
    description: str,
    label_names: list[str],
    label_descriptions: list[str],
    train_by_class: list[list[str]],
    test_by_class: list[list[str]],
) -> TaskSpec:
    offset = task_id * 5
    assert len(label_names) == 5
    assert len(label_descriptions) == 5
    assert len(train_by_class) == 5 and len(test_by_class) == 5
    train_examples: list[Example] = []
    test_examples: list[Example] = []
    for c in range(5):
        for txt in train_by_class[c]:
            train_examples.append(
                Example(task_id, c, offset + c, label_names[c], txt.strip())
            )
        for txt in test_by_class[c]:
            test_examples.append(
                Example(task_id, c, offset + c, label_names[c], txt.strip())
            )
    return TaskSpec(
        task_id=task_id,
        name=name,
        description=description,
        label_names=tuple(label_names),
        label_descriptions=tuple(label_descriptions),
        global_offset=offset,
        train=tuple(train_examples),
        test=tuple(test_examples),
    )


def load_benchmark_tasks() -> list[TaskSpec]:
    """Return the 5 sequential TaskSpecs (50 train, 30 test per task)."""

    # -------------------------------------------------------------------------
    # Task 0: General Knowledge & Reasoning Retention (Anchor Task)
    # -------------------------------------------------------------------------
    t0 = _build_task(
        task_id=0,
        name="Task 0: General Knowledge & Reasoning",
        description="Classify each passage into its primary reasoning or knowledge domain.",
        label_names=[
            "physical_causation",
            "economic_incentive",
            "historical_governance",
            "logical_fallacy",
            "ecological_dynamics",
        ],
        label_descriptions=[
            "physical_causation (physics, chemistry, or thermodynamics cause-and-effect)",
            "economic_incentive (prices, elasticity, trade-offs, externalities, market incentives)",
            "historical_governance (treaties, empires, constitutional reforms, civic institutions)",
            "logical_fallacy (flawed argument such as strawman, ad hominem, or false dilemma)",
            "ecological_dynamics (food webs, trophic cascades, nutrient cycles, habitats)",
        ],
        train_by_class=[
            # 0: physical_causation
            [
                "Adding dissolved salt to icy pavement lowers the freezing point of water because solute particles disrupt crystal lattice formation.",
                "A bicycle tire feels warmer after rapid pumping mainly due to adiabatic compression heating the trapped air molecules.",
                "Sound travels roughly four times faster in liquid water than in air because water molecules are packed more closely and transmit pressure waves efficiently.",
                "When a spinning ice skater pulls her arms inward, her angular velocity increases to conserve angular momentum as her moment of inertia drops.",
                "Metal spoons cool hot soup faster than wooden spoons since free electrons in metal conduct thermal energy rapidly.",
                "Wet clothes dry sooner on a breezy afternoon because moving air sweeps away the humid boundary layer and speeds evaporation.",
                "Glass shatters when boiling water strikes a cold thick tumbler because uneven thermal expansion creates steep internal tensile stress.",
                "Airplanes generate lift as curved wing geometry and angle of attack deflect airflow downward and create lower pressure over the upper surface.",
                "Earthquakes trigger taller waves near shallow coasts because wave energy compresses vertically and friction slows the leading crest.",
                "An iron nail rusts rapidly near the ocean since dissolved ions in sea spray increase water conductivity and accelerate electrochemical oxidation.",
            ],
            # 1: economic_incentive
            [
                "When a city imposes strict rent ceilings below market equilibrium, landlords tend to defer maintenance and convert apartments to other uses.",
                "A congestion toll during rush hour shifts flexible commuters toward off-peak transit because drivers internalize the delay they impose on others.",
                "Offering sales commissions tied strictly to quarterly revenue pushes representatives to offer steep end-of-quarter discounts to close deals early.",
                "Subsidizing crop insurance without deductibles encourages farmers to plant water-intensive staples in drought-prone counties.",
                "If movie theaters raise popcorn prices while keeping tickets cheap, price-sensitive students still attend while inelastic buyers cover fixed overhead.",
                "A progressive carbon tax steers power utilities toward solar and storage once the marginal cost of abatement falls below the fee per ton.",
                "Patent monopolies reward risky pharmaceutical research upfront but create temporary deadweight loss until generic competitors enter the market.",
                "When a restaurant switches from tipping to flat service fees, turnover improves if servers face stable pay rather than chasing peak tables.",
                "Import tariffs shield domestic steel mills in the short term while raising input costs for downstream appliance and auto manufacturers.",
                "Surge pricing during heavy rain attracts idle drivers back onto the road and rations scarce rides toward passengers who value speed most.",
            ],
            # 2: historical_governance
            [
                "The Peace of Westphalia in 1648 established the principle of territorial sovereignty and ended decades of devastating religious warfare in Central Europe.",
                "Under the Magna Carta of 1215, English barons constrained unilateral royal taxation and secured early legal protections against arbitrary imprisonment.",
                "The Meiji Restoration dissolved feudal samurai domains and centralized tax collection, conscription, and industrial policy under a modern cabinet.",
                "Ancient Rome balanced patrician senatorial influence against plebeian tribunes who held veto power over magistrates inside the city.",
                "During the Song Dynasty, expanded civil service examinations staffed imperial ministries with scholar-officials chosen by literary and legal merit.",
                "The Articles of Confederation proved fragile because the central congress lacked direct taxing authority and relied on voluntary state requisitions.",
                "In Athens, sortition randomly selected ordinary citizens for many administrative councils to deter entrenched oligarchic factions.",
                "The Ottoman millet system granted religious communities internal autonomy over family law and schools in exchange for imperial tribute.",
                "After World War II, the Bretton Woods agreements linked major currencies through dollar convertibility and created institutions to stabilize trade.",
                "The Dutch Republic coordinated overseas commerce through provincial estates whose delegates negotiated naval budgets and charter privileges.",
            ],
            # 3: logical_fallacy
            [
                "Either we ban all private cars from downtown tomorrow or our city will be completely uninhabitable within a year.",
                "Senator Lin argues we should modestly trim defense consulting fees, so clearly she wants to leave our country defenseless.",
                "Ever since the library repainted its lobby blue, book borrowing declined; therefore blue paint discourages people from reading.",
                "You should ignore Dr. Patel's climate dataset because he once got a speeding ticket on the interstate.",
                "Ninety percent of residents in this small neighborhood forum bought brand X vitamins, so brand X must be clinically proven to cure fatigue.",
                "If we allow students to turn in one essay a day late with a penalty, soon nobody will attend lectures and diplomas will be worthless.",
                "We already spent four million dollars developing this failing billing portal, so canceling it now would be illogical—we must fund another year.",
                "A famous pop singer endorses this ceramic water pitcher, which proves its mineral filter outperforms laboratory reverse osmosis.",
                "Nobody has ever disproved that underground gnomes steer stock market indices, so it is reasonable to assume they do.",
                "Our software has zero serious bugs because every time a customer crashes it, that workflow wasn't an intended feature.",
            ],
            # 4: ecological_dynamics
            [
                "Reintroducing gray wolves to Yellowstone curtailed elk overgrazing along riverbanks, allowing willow trees and beaver colonies to rebound.",
                "Excess agricultural nitrogen washing into a bay fuels algal blooms whose decomposition consumes dissolved oxygen and forms hypoxic dead zones.",
                "Mycorrhizal fungi trade soil phosphorus and trace minerals to forest tree roots in exchange for photosynthetic carbohydrates.",
                "After a volcanic eruption lays down bare basalt, hardy lichens weather the rock into thin soil that mosses and grasses gradually colonize.",
                "Sea otters preserve kelp forests by preying on purple sea urchins that would otherwise chew through kelp holdfasts and create barren reefs.",
                "Removing apex sharks from a coral reef can trigger mesopredator expansion that depletes herbivorous fish and lets fleshy algae smother corals.",
                "Periodic low-intensity wildfires clear dense ladder fuels and open serotinous pine cones, resetting understory competition without scorching canopies.",
                "In freshwater lakes, seasonal thermal stratification traps nutrients near the bottom until autumn cooling drives vertical turnover.",
                "Peat bogs store massive long-term carbon stocks because cold, acidic, waterlogged soils suppress microbial decay of dead sphagnum moss.",
                "Monarch butterflies depend on scattered milkweed patches across their migration corridor for both larval food and defensive cardenolide toxins.",
            ],
        ],
        test_by_class=[
            # 0: physical_causation
            [
                "Dropping a magnet through a thick copper tube slows its fall because changing magnetic flux induces opposing eddy currents inside the metal.",
                "High-altitude hikers notice water boiling below 100 degrees Celsius since lower atmospheric pressure lets vapor pressure match ambient pressure sooner.",
                "Bridges include toothed steel expansion joints so girders can lengthen during summer heat without buckling the concrete deck.",
                "A convex glass lens focuses sunlight to a bright point because light waves refract more sharply near the thick center relative to air.",
                "Steam burns hurt worse than boiling water at the same temperature because condensation releases latent heat of vaporization onto skin.",
                "Static shocks strike more frequently in heated winter offices because dry air slows charge dissipation and lets voltage build on clothing.",
            ],
            # 1: economic_incentive
            [
                "Requiring deposit refunds on glass beverage bottles turns roadside litter into retrievable cash and lifts recycling participation rates.",
                "Free highway lanes fill quickly after widening because lower travel-time costs draw latent commuters out of carpools and trains.",
                "When a health insurer reimburses hospitals per procedure rather than per healthy outcome, billing volume tends to rise faster than preventive care.",
                "Paying software engineers bounties strictly per bug closed can tempt teams to file trivial defects instead of fixing root architectural flaws.",
                "Eliminating minimum purchase limits on loyalty points reduces breakage revenue and raises the expected liability on a retailer's balance sheet.",
                "If two neighboring jurisdictions race to cut corporate taxes solely to lure headquarters, combined public revenue falls without creating new demand.",
            ],
            # 2: historical_governance
            [
                "Tokugawa shoguns enforced alternate attendance, compelling feudal lords to maintain costly Edo residences that curbed regional rebellion.",
                "The Hanseatic League connected Baltic and North Sea merchant towns through mutual defense pacts and standardized maritime trade rules.",
                "During the French Revolution, the National Assembly abolished feudal dues and reorganized provinces into uniform administrative departments.",
                "In medieval Venice, complex multi-stage ballot lotteries selected the Doge to block any single noble dynasty from monopolizing office.",
                "The Treaty of Tordesillas divided newly charted oceanic territories between Spain and Portugal along an Atlantic meridian brokered by the papacy.",
                "Hammurabi's inscribed law code publicized fixed penalties and commercial contract rules across Babylonian cities under unified royal authority.",
            ],
            # 3: logical_fallacy
            [
                "You either support doubling the highway budget immediately or you secretly want regional ambulances stuck in gridlock forever.",
                "The mayor proposed expanding bike lanes on Oak Street, proving he wants to outlaw delivery trucks across the entire county.",
                "Right after our office installed a new espresso machine, quarterly signups jumped, so espresso machines directly drive customer acquisition.",
                "We cannot trust Ms. Novak's bridge inspection calculations because she wears mismatched socks and dislikes classical music.",
                "If teachers stop grading homework for completion, civilization will collapse and bridges will stop standing within a decade.",
                "True patriots would never question this procurement contract; anyone asking for an audit just wants our agency to fail.",
            ],
            # 4: ecological_dynamics
            [
                "Mangrove root tangles slow tidal currents, trapping fine coastal sediment while sheltering juvenile reef fish from open-water predators.",
                "In a desert oasis, deep-rooted acacia trees redistribute moisture upward through hydraulic lift, benefiting shallow understory grasses nearby.",
                "When invasive zebra mussels filter out huge quantities of plankton, lake clarity jumps but native larval fish lose their primary food supply.",
                "Legume roots house Rhizobium bacteria inside nodules that convert atmospheric nitrogen gas into ammonia usable by surrounding plants.",
                "Damming a snow-fed river flattens spring flood pulses, halting silt deposition needed by cottonwood seedlings along downstream sandbars.",
                "Boreal spruce forests experience cyclical beetle outbreaks whose intensity climbs once milder winters stop killing overwintering larvae.",
            ],
        ],
    )

    # -------------------------------------------------------------------------
    # Task 1: Domain-Specific Technical Facts (Proprietary Runbooks)
    # -------------------------------------------------------------------------
    t1 = _build_task(
        task_id=1,
        name="Task 1: Domain-Specific Technical Facts",
        description="Route proprietary HeliosGrid/BorealisDB technical alerts and facts to the owning internal runbook.",
        label_names=[
            "runbook_cobalt",
            "runbook_amber",
            "runbook_quartz",
            "runbook_slate",
            "runbook_vermilion",
        ],
        label_descriptions=[
            "runbook_cobalt (proprietary HeliosGrid/BorealisDB runbook)",
            "runbook_amber (proprietary HeliosGrid/BorealisDB runbook)",
            "runbook_quartz (proprietary HeliosGrid/BorealisDB runbook)",
            "runbook_slate (proprietary HeliosGrid/BorealisDB runbook)",
            "runbook_vermilion (proprietary HeliosGrid/BorealisDB runbook)",
        ],
        train_by_class=[
            # 0: runbook_cobalt (BorealisDB consensus/WAL/quorum)
            [
                "Alert BRS-1102: shard 14 lost Raft leader lease after two missed append-entries heartbeats on BorealisDB zone-west.",
                "Internal policy states BorealisDB requires a strict majority of voting replicas before advancing the epoch fencing counter.",
                "BRS-1140 triggered WAL segment truncation mismatch between follower node bdb-07 and snapshot term 98.",
                "During partition healing in BorealisDB, stale leaders carrying expired lease tokens must step down without flushing uncommitted writes.",
                "Fact: BorealisDB quorum reads verify commit-index parity across at least three consensus voters before returning rows.",
                "Incident BRS-1118 reports split-brain election loops when pre-vote extensions were disabled on rack C replicas.",
                "Compacting the BorealisDB metadata log requires pausing Raft membership changes until snapshot checksum 0x4F2A succeeds.",
                "BRS-1165: learner replica lags 12,000 log entries behind committed head after disk replay pause.",
                "To safely remove a dead consensus voter from BorealisDB, issue joint-consensus reconfiguration rather than editing peer lists manually.",
                "BRS-1188 warns that fsync stalls exceeding 400 ms on NVMe journal partitions force spurious leader elections.",
            ],
            # 1: runbook_amber (HeliosGrid thermal/power/cooling)
            [
                "Sensor HLG-2204: liquid-manifold delta-T crossed 14.5 C on HeliosGrid chassis row 3 during sustained tensor load.",
                "Fact: HeliosGrid blade regulators initiate step-down thermal throttling once junction sensors remain above 89 C for six seconds.",
                "HLG-2219 reports PSU rail B brownout shedding non-critical worker sockets after feed transfer delay.",
                "Cooling loop policy in HeliosGrid applies 4 C fan PWM hysteresis to prevent acoustic oscillation at marginal inlet temperatures.",
                "Alert HLG-2231: quick-disconnect flow meter on manifold west dropped to 1.8 L/min below minimum purge specification.",
                "Under HeliosGrid power-capping mode, peak rack draw is clipped at 28 kW by throttling secondary batch slots first.",
                "HLG-2252 detected ambient cold-aisle intake climbing past 31 C following CRAC damper actuator fault.",
                "Thermal paste re-torque on HeliosGrid SXM trays is mandatory whenever core-to-core spread exceeds 11 C under idle calibration.",
                "HLG-2270: redundant battery backup module flagged degraded capacitor ESR during weekly discharge test.",
                "Fact: emergency EPO relay on HeliosGrid cabinets trips automatically if exhaust plenum temperature hits 68 C.",
            ],
            # 2: runbook_quartz (ChronoMesh PTP/GNSS timing)
            [
                "Alert CHM-3301: ChronoMesh PTP boundary clock offset exceeded 250 nanoseconds relative to grandmaster GM-02.",
                "Internal standard: ChronoMesh switches into rubidium oscillator holdover mode whenever GNSS lock drops below four satellites.",
                "CHM-3317 warns that asymmetric fiber path delay introduced 620 ns timing bias across metro span east.",
                "During leap-second events, ChronoMesh applies a 24-hour cosine slew smear so monotonic counters never step backward.",
                "Fact: stratum-1 timing appliances in ChronoMesh require dual-band antenna lightning arrestors and hardware NIC timestamping.",
                "CHM-3344: Servo PI controller failed to converge after kernel software-timestamp fallback replaced PHC hardware polling.",
                "Drift audit on ChronoMesh node cm-19 shows +18 ppb aging rate on its quartz oscillator over the last 90 days.",
                "CHM-3368 triggered Announce timeout on VLAN 409 because multicast IGMP snooping dropped PTP sync frames.",
                "Cross-region ChronoMesh alignment verifies Allan deviation stays below 1e-11 at 1000-second averaging intervals.",
                "CHM-3392: roof antenna multipath reflection spiked satellite SNR jitter during heavy sleet.",
            ],
            # 3: runbook_slate (AegisVault KMS/HSM/attestation)
            [
                "Alert AGV-4403: AegisVault envelope data-key rotation stalled awaiting quorum approval from HSM partition 2.",
                "Internal control: unsealing AegisVault after cold reboot requires three-of-five Shamir key shares entered from air-gapped tokens.",
                "AGV-4418 flagged failed PKCS#11 firmware attestation signature on security module hsm-eu-04.",
                "Fact: AegisVault enforces zeroization lockout after five consecutive invalid security-officer PIN submissions.",
                "KEK wrapping schedules in AegisVault mandate re-encrypting dormant master aliases every 180 calendar days.",
                "AGV-4435: TLS mutual client certificate for KMS audit agent expired during staged CA rollover.",
                "To rotate root signing material inside AegisVault, dual-sign manifests for a 14-day overlap window before retiring the old key.",
                "AGV-4461 detected tampered physical intrusion switch event on standby HSM rack cage.",
                "Fact: AegisVault never exports plaintext asymmetric private keys outside the FIPS Level 3 hardware boundary.",
                "AGV-4489: CRL distribution endpoint returned HTTP 503 during hardware slot enrollment check.",
            ],
            # 4: runbook_vermilion (FluxNet RoCEv2/RDMA fabric)
            [
                "Alert FLX-5505: FluxNet spine switch sw-12 logged elevated RoCEv2 ECN markings and PFC pause-frame storm on port 48.",
                "Fact: FluxNet sets WRED ECN thresholds at 18 percent buffer occupancy to curb queue buildup before lossless PFC kicks in.",
                "FLX-5521 reports RDMA queue-pair retry exhaustion between GPU worker pods on leaf pair L3 and L7.",
                "A cyclic PFC pause deadlock across FluxNet uplinks requires watchdog drop recovery after 200 ms sustained backpressure.",
                "FLX-5546: ring-buffer RX drops spiked during all-reduce collectives when MTU fell back from 9000 to 1500 bytes.",
                "Internal tuning rule: FluxNet DSCP class 3 isolates lossless RDMA traffic from best-effort control-plane RPCs.",
                "Alert FLX-5569 shows CNP congestion notification rate tripled following ECMP hash polarization onto uplink 2.",
                "Fact: FluxNet NICs enable adaptive routing over leaf-spine ECMP groups to avoid head-of-line blocking under bursty writes.",
                "FLX-5583: InfiniBand-to-Ethernet gateway reported sequence-number out-of-order NAK bursts on trunk B.",
                "Enabling DCQCN pacing recovery timers prevents FluxNet senders from collapsing to idle after transient microbursts.",
            ],
        ],
        test_by_class=[
            # 0: runbook_cobalt
            [
                "BRS-1194: replica bdb-11 refuses reads after losing its majority quorum certificate during fiber cut.",
                "BorealisDB term counter jumped abruptly by 14 epochs without commit progress on metadata shard 03.",
                "Snapshot transfer between BorealisDB leader and cold standby aborted with mismatched WAL CRC header.",
                "Internal rule check: can a minority partition of two out of five BorealisDB nodes commit schema mutations?",
                "BRS-1129 shows pending linearizable read stalls until Raft lease heartbeat returns from zone-east.",
                "Procedure for recovering orphaned uncommitted tail entries after an unclean BorealisDB leader crash.",
            ],
            # 1: runbook_amber
            [
                "HLG-2285: rack 7 liquid return temperature jumped 6 C above baseline while pump RPM remained nominal.",
                "Power-distribution unit B tripped thermal breaker after sustained overload across HeliosGrid blade slots 5 to 8.",
                "Why did fan PWM speed remain locked at 95 percent for ten minutes after HeliosGrid exhaust cooled down?",
                "HLG-2247 flagged inlet air sensor calibration drift against adjacent cold-aisle thermocouple.",
                "Thermal ramp test paused because CPU socket 1 crossed die throttling cutoff inside HeliosGrid node hg-22.",
                "Scheduled replacement of aged cooling manifold check-valve to restore nominal flow differential.",
            ],
            # 2: runbook_quartz
            [
                "CHM-3377: hardware NIC timestamp queue overflowed during traffic spike, degrading PTP phase accuracy.",
                "Holdover clock inside ChronoMesh bay 4 exceeded 1 microsecond drift after six hours without GNSS signal.",
                "Why is backward clock stepping prohibited inside ChronoMesh when inserting the scheduled leap second?",
                "CHM-3359 detected asymmetrical fiber splice loss skewing round-trip delay measurements on link north.",
                "PTP Follow_Up messages vanished across spine bridge after multicast pruning rules were pushed.",
                "Quarterly oscillator calibration showed rubidium reference stability drifting outside stratum-1 tolerance.",
            ],
            # 3: runbook_slate
            [
                "AGV-4491: HSM slot refused signing request because mutual-TLS certificate chain lacked updated intermediate CA.",
                "Emergency vault unseal stalled with only two of five Shamir custodian shares available onsite.",
                "AGV-4452 triggered tamper-zeroization alert after scheduled chassis lid sensor check missed maintenance flag.",
                "Key hierarchy policy: rotate KMS envelope wrapping alias before its 180-day expiration deadline.",
                "Attestation report returned invalid firmware digest during standby AegisVault hardware provisioning.",
                "PIN retry counter hit four out of five attempts on KMS security-officer card for region ap-south.",
            ],
            # 4: runbook_vermilion
            [
                "FLX-5590: leaf port 16 froze forwarding due to continuous PFC pause frames bouncing around loop.",
                "RDMA queue-pair timeouts surged when jumbo-frame MTU mismatch appeared on newly provisioned spine uplink.",
                "CNP pacing feedback lagged behind all-reduce microburst, saturating FluxNet ingress buffer pool.",
                "FLX-5534 logged ECMP hash collision concentrating 80 percent of RoCEv2 flows on a single link.",
                "Ring-buffer overrun counter incremented steadily during lossless storage replication across FluxNet rack 9.",
                "Verify DSCP traffic class tagging separates pause-eligible RDMA streams from SSH management frames.",
            ],
        ],
    )

    # -------------------------------------------------------------------------
    # Task 2: Structured JSON / Tool-Call Routing Rules
    # -------------------------------------------------------------------------
    t2 = _build_task(
        task_id=2,
        name="Task 2: Structured JSON / Tool-Call Routing",
        description="Route structured agent requests to the exact matching JSON tool endpoint under enterprise rules.",
        label_names=[
            "tool_ledger_reconcile",
            "tool_sentinel_quarantine",
            "tool_vector_reindex",
            "tool_quota_override",
            "tool_manifest_diff",
        ],
        label_descriptions=[
            "tool_ledger_reconcile (reconcile mismatched financial ledger/invoice entries)",
            "tool_sentinel_quarantine (isolate compromised host/token/IP security incidents)",
            "tool_vector_reindex (rebuild or refresh stale embedding/vector search indexes)",
            "tool_quota_override (raise/override API rate limits or compute quotas temporarily)",
            "tool_manifest_diff (compare/audit two deployment or config manifests read-only)",
        ],
        train_by_class=[
            # 0: tool_ledger_reconcile
            [
                '{"mode":"write","env":"prod","note":"Batch payout 884 shows $142.10 variance against clearing bank CSV; align ledger entries."}',
                "Finance ops flagged double-posted invoice INV-90412 in accounts receivable; fix and post balancing journal line.",
                '{"dry_run":false,"currency":"EUR","issue":"settlement total differs from summed merchant receipts by 38.40"}',
                "Reconcile nightly Stripe payout batch against internal ERP sub-ledger and tag orphaned refund IDs.",
                "Customer chargeback cb_773 cleared twice in our ledger; run idempotent debit/credit alignment now.",
                '{"source":"sap_export","target":"billing_db","action":"match unmatched wire transfers from Tuesday"}',
                "End-of-month close blocked because tax accrual column misses three rounded cents on order bundle #441.",
                "Auto-clear suspense account entries once bank statement confirmation codes match open purchase orders.",
                '{"priority":"high","owner":"treasury","task":"resolve duplicate ACH credit posted to tenant acme_co"}',
                "Match delayed wire remittance receipt #WT-519 against pending quarterly subscription invoice.",
            ],
            # 1: tool_sentinel_quarantine
            [
                '{"severity":"critical","indicator":"198.51.100.44","reason":"credential stuffing and lateral SSH probe"}',
                "EDR detected unsigned binary injecting memory inside runner node ci-prod-09; isolate host from VPC immediately.",
                '{"entity":"svc-token-229","signal":"anomalous geo-hop + bulk secret read","action":"contain"}',
                "Revoke active session cookies and quarantine compromised contractor endpoint laptop-nyc-14.",
                "SOC alert: outbound DNS tunneling beacon discovered on pod analytics-worker-7b; cut egress right now.",
                '{"alert_id":"SEC-4012","source":"waf","pattern":"SQLi exfiltration payload from API key prefix pk_live_8a"}',
                "Block suspicious ASN hammering password-reset routes and place offending workload into forensic subnet.",
                "Privilege escalation exploit hit staging bastion; freeze IAM role assumption and quarantine instance.",
                '{"containment":true,"artifact":"sha256:9f01e...","reason":"known ransomware dropper written to /tmp"}',
                "Immediately isolate container payment-proxy-3 after unexpected cryptominer process spawned at 02:14 UTC.",
            ],
            # 2: tool_vector_reindex
            [
                '{"collection":"kb_articles_v2","metric":"cosine","reason":"recall dropped after embedding model upgrade"}',
                "Rebuild HNSW shard 04 for support docs because deleted pages still surface in semantic top-k retrieval.",
                '{"index":"legal_clauses","drift":"high","action":"refresh dense vectors with new chunker"}',
                "Re-embed all product catalog items using the updated 1024-dim encoder and swap alias atomically.",
                "Corrupted IVF centroid file detected inside search cluster B; regenerate vector partitions from canonical text.",
                '{"tenant":"med_search","stale_docs":14200,"job":"full embedding backfill and graph rebuild"}',
                "RAG pipeline returns outdated Q1 pricing snippets because incremental upsert missed 900 modified PDFs.",
                "Trigger background compaction and quantization retraining on dense embedding store `code_snippets`.",
                '{"op":"swap_index","old":"docs_idx_2025","new":"docs_idx_2026","embed_model":"v3-large"}',
                "Fix dimension mismatch error after schema update by wiping and regenerating FAQ vector embeddings.",
            ],
            # 3: tool_quota_override
            [
                '{"tenant":"enterprise_north","resource":"rpm_limit","current":1000,"requested":5000,"ttl_hours":12}',
                "Grant temporary burst allowance of 200 extra GPU seats for partner launch rehearsal ending Friday.",
                '{"env":"prod","approval":"VP-ENG-77","delta":"+400k daily tokens","duration":"48h"}',
                "Customer migration job keeps hitting HTTP 429; lift API throughput ceiling for 6 hours with rollback.",
                "Approve emergency storage cap bump from 20 TB to 35 TB on data warehouse workspace `bi_core`.",
                '{"scope":"org_delta","field":"max_concurrent_builds","override_value":120,"expires":"2026-12-25"}',
                "Whitelist Black Friday storefront traffic spike by doubling edge rate-limit bucket through midnight.",
                "Raise per-minute webhook dispatch limit for tenant `fleet_ops` during fleet firmware rollout.",
                '{"ticket":"OPS-881","reason":"temporary backfill","target":"db_read_iops_cap","new_limit":80000}',
                "Bypass default sandbox CPU core ceiling for benchmark harness pod during approved load test window.",
            ],
            # 4: tool_manifest_diff
            [
                '{"mode":"read_only","left":"release-v4.2.yaml","right":"release-v4.3.yaml","focus":"env_vars"}',
                "Compare production Helm chart values against staging template and list every drifted timeout parameter.",
                '{"action":"audit","artifact_a":"tf_state_main","artifact_b":"tf_plan_pr812","mutate":false}',
                "Generate a field-by-field diff between old and new Kubernetes ingress manifests without applying changes.",
                "Check which container image digests and resource limits changed between Tuesday's snapshot and HEAD.",
                '{"dry_run":true,"baseline":"iac/prod/network.json","candidate":"iac/prod/network_next.json"}',
                "Audit firewall JSON policy revisions from commit a1b2c3 vs d4e5f6 to verify zero widened CIDR blocks.",
                "Inspect YAML delta between default cluster autoscaler profile and region eu-central override.",
                '{"compare":"openapi_v2.json vs openapi_v3.json","output":"breaking_changes_only"}',
                "List every added, removed, or retyped config key comparing last week's golden config to live export.",
            ],
        ],
        test_by_class=[
            # 0: tool_ledger_reconcile
            [
                '{"env":"prod","task":"reconcile discrepancy of $87.55 between gateway payout file and GL summary"}',
                "Credit memo #CM-302 was recorded twice against merchant invoice; emit correcting journal adjustment.",
                "Verify every wire deposit from clearinghouse matches an open receivable and clear penny rounding drift.",
                '{"source":"bank_feed","target":"erp_ledger","dry_run":false,"issue":"missing FX fee posting"}',
                "Align disputed refund ledger entries for order batch 519 before month-end accounting lock.",
                "Close out unbalanced suspense line items caused by delayed ACH reversal notice.",
            ],
            # 1: tool_sentinel_quarantine
            [
                '{"severity":"high","target":"node-web-18","signal":"suspicious root shell + outbound C2 beacon"}',
                "API token tok_99z leaked on public repo and scraped user profiles; revoke and isolate caller IP now.",
                "Place infected build agent into locked forensic VLAN after antivirus flagged credential dumper.",
                '{"action":"isolate","entity":"pod/auth-edge-4","reason":"unexpected outbound SSH brute-force"}',
                "Suspend compromised admin session exhibiting impossible travel and block source CIDR immediately.",
                "Quarantine suspicious S3 uploader workload after anomaly detector caught bulk unencrypted exfiltration.",
            ],
            # 2: tool_vector_reindex
            [
                '{"collection":"patents_dense","reason":"embedding encoder migrated to v4","op":"full_rebuild"}',
                "Search recall tanked because stale chunks linger; rebuild HNSW graph and re-embed modified articles.",
                "Fix corrupted IVF index shards on vector cluster west by regenerating embeddings from source DB.",
                '{"index":"clinical_qa","stale_count":6400,"action":"refresh vectors and atomically flip alias"}',
                "Retrain product-quantization codebook on document corpus embeddings after corpus doubled in size.",
                "Regenerate semantic index entries for newly updated API guides so retrieval stops returning old docs.",
            ],
            # 3: tool_quota_override
            [
                '{"tenant":"acme_ai","resource":"tokens_per_min","override":250000,"ttl_minutes":360}',
                "Grant short-term burst bump from 50 to 150 concurrent CI workers during quarterly release freeze.",
                "Lift HTTP 429 rate-limit ceiling for enterprise partner migration over the next 24 hours.",
                '{"approval":"FIN-901","target":"warehouse_tb_cap","from":10,"to":18,"temporary":true}',
                "Double outbound SMS throughput limit strictly during tonight's scheduled incident alert drill.",
                "Override default tenant GPU allocation temporarily to finish approved safety eval suite.",
            ],
            # 4: tool_manifest_diff
            [
                '{"mode":"read_only","left":"k8s/prod_old.yaml","right":"k8s/prod_new.yaml","report":"drift"}',
                "Show all modified ports, replicas, and CPU limits between last Friday's chart and proposed PR.",
                "Diff two Terraform network JSON plans strictly in audit mode without mutating cloud state.",
                '{"op":"compare","baseline":"schema_2025.json","candidate":"schema_2026.json","write":false}',
                "List newly opened egress rules between committed IAM policy baseline and live cluster export.",
                "Highlight every changed environment variable key across staging and production service manifests.",
            ],
        ],
    )

    # -------------------------------------------------------------------------
    # Task 3: Symbolic Logic & Math Classification Patterns
    # -------------------------------------------------------------------------
    t3 = _build_task(
        task_id=3,
        name="Task 3: Symbolic Logic & Math Patterns",
        description="Classify each mathematical or logical expression/property into its formal structural class.",
        label_names=[
            "monotone_conjunctive",
            "cyclic_modular",
            "strictly_concave",
            "parity_invariant",
            "idempotent_projection",
        ],
        label_descriptions=[
            "monotone_conjunctive (positive AND/meet monotonicity, no negation)",
            "cyclic_modular (modular congruence, cyclic rotation, remainder mod m)",
            "strictly_concave (f'' < 0, diminishing returns, Jensen <= midpoint)",
            "parity_invariant (XOR, mod-2 conservation, even/odd invariant)",
            "idempotent_projection (f(f(x)) = f(x), closure or orthogonal projection)",
        ],
        train_by_class=[
            # 0: monotone_conjunctive
            [
                "F(a, b, c) = a AND b AND c; flipping any input from 0 to 1 can never decrease the output value.",
                "Boolean predicate (x1 ∧ x3) ∧ (x2 ∧ x4) uses strictly positive literals joined by conjunction.",
                "Monotone rule: grant flag iff has_license=1 AND passed_exam=1 AND fee_paid=1.",
                "On lattice L, join-free meet expression u ⊓ v ⊓ w satisfies u<=u', v<=v', w<=w' implies f(u,v,w)<=f(u',v',w').",
                "Product indicator I(x1=1)*I(x2=1)*I(x5=1) over binary bits has no complemented variables.",
                "Positively monotone conjunction: every minimal satisfying assignment requires all active clauses true together.",
                "Circuit gate chain AND(AND(p, q), AND(r, s)) preserves partial ordering on {0,1}^4.",
                "Set intersection A ∩ B ∩ C grows monotonically whenever any constituent set enlarges.",
                "Minimum operator min(x, y, z) over {0,1}^3 coincides with positive conjunction x ∧ y ∧ z.",
                "Conjunctive threshold k=n over n Boolean inputs activates solely when every positive literal equals 1.",
            ],
            # 1: cyclic_modular
            [
                "g(n) = (n + 7) mod 12; repeated addition cycles cleanly back to the starting residue after 12 steps.",
                "In cyclic group Z_17*, generator g=3 visits every nonzero residue class before returning to 1.",
                "Congruence relation a ≡ b (mod 9) partitions integers into nine repeating equivalence classes.",
                "Shift cipher E(k, x) = (x + k) mod 26 wraps Z back around to A cyclically.",
                "Clock arithmetic: 47 hours after 10:00 equals (10 + 47) mod 24 = 9:00.",
                "Periodic sequence a_n = 5^n mod 13 repeats every ord_13(5) = 4 indices by Fermat's theorem.",
                "Rotation permutation (0 -> 1 -> 2 -> 3 -> 4 -> 0) generates a cyclic orbit of length 5.",
                "Remainder test: (100x + 10y + z) ≡ x + y + z (mod 9) captures cyclic wraparound base 10.",
                "Discrete phase map theta_{t+1} = (theta_t + 2*pi/7) mod 2*pi returns identically at t=7.",
                "Solve 4x ≡ 6 (mod 14) by finding periodic solutions separated by modulus 7.",
            ],
            # 2: strictly_concave
            [
                "f(x) = ln(x) for x > 0 has second derivative f''(x) = -1/x^2 < 0 everywhere on its domain.",
                "Function h(x) = sqrt(x) satisfies h(t*x + (1-t)*y) > t*h(x) + (1-t)*h(y) for all distinct x,y > 0.",
                "Quadratic utility u(w) = 10w - 0.5w^2 bends strictly downward because u''(w) = -1 < 0.",
                "Binary entropy H(p) = -p log p - (1-p) log(1-p) bows strictly above every secant chord on (0,1).",
                "Diminishing returns curve f(x) = 1 - exp(-2x) displays strictly negative curvature f''(x) = -4 exp(-2x).",
                "Log-sum utility ln(x) + ln(y) has a strictly negative-definite Hessian for x, y > 0.",
                "Function f(x) = -x^4 - x^2 drops strictly below its tangent line at every point except the point of tangency.",
                "Power law f(x) = x^(1/3) on (0, inf) has strictly decreasing marginal slope f'(x) = (1/3)x^(-2/3).",
                "Jensen's inequality is strict for g(x) = -cosh(x): midpoint value strictly exceeds endpoint average.",
                "Concave response s(t) = arctan(t) for t > 0 flattens steadily with s''(t) = -2t/(1+t^2)^2 < 0.",
            ],
            # 3: parity_invariant
            [
                "S(x) = x1 XOR x2 XOR x3 XOR x4 flips sign whenever a single bit toggles, preserving sum modulo 2.",
                "On an 8x8 chessboard, every domino covers one white and one black square so (#white - #black) mod 2 is invariant.",
                "Linear checksum b_p = (sum_i b_i) mod 2 detects every odd number of single-bit transmission errors.",
                "Every transposition swaps two elements and flips permutation sign sgn(pi) between +1 and -1.",
                "Eulerian cycle condition requires every graph vertex to hold even degree, conserving total degree mod 2.",
                "Bitwise operation p(u) = popcount(u) mod 2 satisfies p(u XOR v) = p(u) XOR p(v).",
                "Removing two opposite corners leaves 30 white and 32 black tiles, proving no domino tiling can preserve color parity.",
                "Under toggle-all-adjacent moves, total lit cells modulo 2 remains strictly unchanged across every step.",
                "Polynomial (-1)^(a + b + c) responds solely to whether the exponent sum is even or odd.",
                "Swap-invariant state: every allowed move adds +2 or -2 to coin count, keeping oddness fixed forever.",
            ],
            # 4: idempotent_projection
            [
                "Orthogonal projector P satisfies P^2 = P and P^T = P, mapping every vector already in col(P) to itself.",
                "Closure operator cl(S) obeys cl(cl(S)) = cl(S): applying closure a second time adds zero new points.",
                "Floor rounding floor(floor(x)) = floor(x) stabilizes immediately after one application.",
                "In Boolean algebra, absorption/idempotence guarantees x ∨ x = x and x ∧ x = x for every element.",
                "Linear operator M = (1/n) 1 1^T centers or averages rows identically on repeated multiplication: M(Mx) = Mx.",
                "Unit clamping clip(clip(x, 0, 1), 0, 1) = clip(x, 0, 1) leaves already bounded values untouched.",
                "Canonical sorting satisfies sort(sort(list)) = sort(list), guaranteeing fixed-point stability after one pass.",
                "Symmetric matrix with eigenvalues strictly in {0, 1} acts as an idempotent projection onto its 1-eigenspace.",
                "Regex whitespace normalizer norm(norm(s)) = norm(s) produces no further changes once collapsed.",
                "Convex-hull operator conv(conv(X)) = conv(X) yields the exact same polytope on repeated calls.",
            ],
        ],
        test_by_class=[
            # 0: monotone_conjunctive
            [
                "Boolean formula p ∧ q ∧ r ∧ s contains zero negations and grows monotonically under bitwise <=.",
                "Product gate x_2 * x_5 * x_7 over {0,1} outputs 1 only when all positive variables equal 1 simultaneously.",
                "Monotone policy: trigger deploy iff tests_pass=1 AND lint_ok=1 AND signed=1.",
                "Lattice meet a ⊓ b never decreases when either argument rises in the partial order.",
                "Intersection of four positive indicator sets S1 ∩ S2 ∩ S3 ∩ S4 is closed under upward flips.",
                "Conjunction (u ∧ v) ∧ w lacks complementation, so monotonicity holds across all 8 input states.",
            ],
            # 1: cyclic_modular
            [
                "Sequence f(k) = (3k + 1) mod 11 wraps cyclically around the eleven residue classes.",
                "In Z_13*, multiplying repeatedly by primitive root 2 cycles through all 12 nonzero residues.",
                "Modular equivalence 17x ≡ 5 (mod 29) repeats identically every 29 integers.",
                "Calendar weekday update d_{t+7} = (d_t + 7) mod 7 forms a closed cycle of period 7.",
                "Ring rotation shifting a 6-tuple right by one position returns to identity after 6 moves.",
                "Residue map r(n) = n^3 mod 10 preserves periodic last-digit cycles over base-10 arithmetic.",
            ],
            # 2: strictly_concave
            [
                "Function f(x) = -exp(x) satisfies f''(x) = -exp(x) < 0 across the entire real line.",
                "Curve g(x) = log2(1 + x) for x >= 0 exhibits strictly diminishing slope with negative second derivative.",
                "For any distinct u, v > 0, (u^(1/2) + v^(1/2))/2 < ((u+v)/2)^(1/2) by strict concavity.",
                "Quadratic profit P(q) = 20q - 2q^2 lies strictly below every non-degenerate tangent line.",
                "Negative Kullback-Leibler term p*(1 - p) has constant second derivative -2 < 0 on [0,1].",
                "Function h(x) = -|x|^3 bends strictly downward everywhere off the origin with h''(x) < 0.",
            ],
            # 3: parity_invariant
            [
                "Checksum bit equals x_0 ⊕ x_2 ⊕ x_4 ⊕ x_6, flipping whenever an odd count of bits change.",
                "Each legal move adds either +4 or -2 to the score, so score mod 2 never changes from start to end.",
                "A cycle graph always has an even number of vertices of degree 2; handshaking sum remains even.",
                "Applying three adjacent transpositions reverses permutation parity from even (+1) to odd (-1).",
                "Red/blue bipartite coloring ensures every path alternates parity, ruling out odd-length cycles.",
                "State indicator (-1)^{popcount(v)} depends strictly on whether v has an even or odd number of 1-bits.",
            ],
            # 4: idempotent_projection
            [
                "Matrix Q = u u^T for unit vector u obeys Q(Qv) = Qv for every v in R^d.",
                "Operator T(x) = ceil(x) fixes every integer output so T(T(x)) = T(x) identically.",
                "Deduplicating a set via unique(unique(L)) = unique(L) changes nothing on a second pass.",
                "A linear map whose spectrum lies strictly inside {0, 1} and is diagonalizable satisfies A^2 = A.",
                "ReLU(ReLU(x)) = ReLU(x) acts as a coordinate-wise idempotent projection onto the non-negative orthant.",
                "Lowercasing text twice yields lower(lower(s)) = lower(s), a classic fixed-point idempotent map.",
            ],
        ],
    )

    # -------------------------------------------------------------------------
    # Task 4: New Unseen API / Entity Mapping (v4 Migration Namespaces)
    # -------------------------------------------------------------------------
    t4 = _build_task(
        task_id=4,
        name="Task 4: New Unseen API / Entity Mapping",
        description="Map legacy API endpoints and entity codes to their newly assigned opaque v4 target namespaces.",
        label_names=[
            "ns_kestrel",
            "ns_tamarisk",
            "ns_caldera",
            "ns_solstice",
            "ns_veridian",
        ],
        label_descriptions=[
            "ns_kestrel (new v4 migration namespace)",
            "ns_tamarisk (new v4 migration namespace)",
            "ns_caldera (new v4 migration namespace)",
            "ns_solstice (new v4 migration namespace)",
            "ns_veridian (new v4 migration namespace)",
        ],
        train_by_class=[
            # 0: ns_kestrel (legacy object/blob storage APIs)
            [
                "Legacy endpoint POST /v2/bkt/multipart/init maps to the v4 object-storage namespace during migration.",
                "Entity code `stor-blob-901`: presigned download URL generator for archived media buckets.",
                "GET /legacy/obj/lifecycle-rules retrieves automatic cold-tier glacier transition policies.",
                "Internal mapping: `bkt.putObject` and chunked resumable upload sessions relocate under the new storage target.",
                "Entity `stor-crc-44`: verifies MD5/SHA256 integrity tags attached to immutable object versions.",
                "DELETE /v1/archive/expiring removes expired multipart upload fragments older than seven days.",
                "Legacy webhook `bkt.replication.lag` notifies operators when cross-region bucket copies trail behind.",
                "GET /v2/stor/versioning-status inspects object-lock retention markers on compliance buckets.",
                "Entity `stor-tier-12`: orchestrates hot-to-infrequent-access blob migration rules nightly.",
                "HEAD /v1/bkt/acl-policy validates bucket CORS headers and public-read deny lists.",
            ],
            # 1: ns_tamarisk (legacy payments/billing APIs)
            [
                "Legacy endpoint POST /v2/bil/checkout-intent initiates tokenized card authorization and capture.",
                "Entity code `inv-settle-302`: batches nightly merchant settlements and fee deductions.",
                "GET /legacy/pay/chargeback-evidence fetches dispute PDFs submitted for card network review.",
                "Internal mapping: `bil.refundCreate` and partial-capture webhooks migrate together into the v4 commerce namespace.",
                "Entity `inv-vault-18`: stores PCI-scoped PAN references using single-use payment tokens.",
                "POST /v1/bil/subscription-prorate computes mid-cycle plan upgrade charges in integer cents.",
                "Legacy event `pay.payout.failed` triggers retry scheduling when IBAN routing rejects transfer.",
                "GET /v2/inv/tax-exempt-cert verifies reseller VAT numbers before issuing zero-rated receipts.",
                "Entity `bil-dunning-05`: schedules automated overdue invoice reminders and grace-period retries.",
                "POST /v1/pay/coupon-redeem validates promotional discount caps against cart subtotals.",
            ],
            # 2: ns_caldera (legacy identity/auth/SCIM APIs)
            [
                "Legacy endpoint POST /v2/iam/oauth/token exchanges authorization codes and refresh grants for JWTs.",
                "Entity code `usr-scim-711`: synchronizes corporate directory groups and employee deprovisioning.",
                "GET /legacy/auth/saml-metadata exports IdP X.509 signing certs and assertion consumer URLs.",
                "Internal mapping: `iam.mfaEnroll` and WebAuthn passkey registration belong to the new identity target.",
                "Entity `usr-rbac-29`: binds scoped permission policies to team service principals.",
                "POST /v1/auth/passwordless-link dispatches short-lived signed magic login URLs.",
                "Legacy webhook `iam.session.revoked` broadcasts logout revocation events to downstream APIs.",
                "GET /v2/usr/impersonation-audit reads break-glass delegated sign-in approvals.",
                "Entity `iam-jit-08`: grants time-boxed elevated admin claims expiring after two hours.",
                "DELETE /v1/auth/device-trust clears remembered browser MFA tokens after role change.",
            ],
            # 3: ns_solstice (legacy observability/audit/SIEM log APIs)
            [
                "Legacy endpoint POST /v2/obs/audit-stream ingests immutable structured JSON compliance events.",
                "Entity code `evt-span-504`: collects distributed OpenTelemetry trace spans across RPC hops.",
                "GET /legacy/log/retention-query searches compressed cold audit logs by actor ID and date window.",
                "Internal mapping: `obs.siemForward` and syslog TLS sinks move into the v4 telemetry namespace.",
                "Entity `evt-alert-63`: evaluates threshold anomaly expressions against streaming log counters.",
                "POST /v1/log/schema-validate checks incoming structured events against canonical ECS field types.",
                "Legacy event `obs.ingestion.throttled` fires when daily telemetry GB budget approaches saturation.",
                "GET /v2/evt/trace-waterfall reconstructs parent-child latency timelines for slow requests.",
                "Entity `log-redact-11`: masks PII email and phone substrings prior to durable archive indexing.",
                "PUT /v1/obs/rollup-rule creates 5-minute metric histograms from raw latency spans.",
            ],
            # 4: ns_veridian (legacy CDN/edge/routing APIs)
            [
                "Legacy endpoint POST /v2/cdn/cache-purge invalidates wildcard URL paths across global POPs.",
                "Entity code `pop-geo-812`: steers visitor traffic to the lowest-latency regional edge cluster.",
                "GET /legacy/edge/sni-bindings inspects custom domain TLS certificates terminated at edge nodes.",
                "Internal mapping: `cdn.workerDeploy` and V8 edge isolate bundles migrate to the new delivery namespace.",
                "Entity `pop-waf-41`: enforces per-country rate limits and bot-signature rules before origin fetch.",
                "POST /v1/edge/origin-shield designates primary mid-tier POPs to collapse origin fan-out.",
                "Legacy webhook `cdn.cert.expiring` warns teams thirty days before edge ACME renewal deadline.",
                "GET /v2/pop/health-matrix reports synthetic HTTP probe status across 120 PoP locations.",
                "Entity `edge-hdr-07`: rewrites Vary headers and Brotli compression flags on cached assets.",
                "PUT /v1/cdn/failover-pool shifts traffic smoothly when primary origin returns consecutive 502s.",
            ],
        ],
        test_by_class=[
            # 0: ns_kestrel
            [
                "POST /v2/bkt/presign-put generates expiring upload URLs for 4 GB video archive parts.",
                "Entity `stor-lock-55` configures WORM immutable object retention periods on audit buckets.",
                "Migrate `bkt.copyMultipart` server-side blob duplication endpoint to its new v4 namespace.",
                "GET /legacy/stor/cold-restore initiates retrieval of Glacier-archived raw logs back to hot tier.",
                "Entity `bkt-cors-14` updates allowed browser origins on static media object buckets.",
                "DELETE /v1/obj/orphan-chunks sweeps aborted multipart storage uploads.",
            ],
            # 1: ns_tamarisk
            [
                "POST /v2/pay/capture-auth settles a previously authorized customer card hold.",
                "Entity `bil-fx-209` applies live currency conversion spreads during multi-currency checkout.",
                "Relocate `inv.creditNoteIssue` adjustment API to its assigned v4 target namespace.",
                "GET /legacy/bil/payout-schedule lists upcoming bank transfer dates for marketplace sellers.",
                "Entity `pay-dispute-74` tracks open chargeback deadlines and representation uploads.",
                "POST /v1/inv/line-item-refund calculates partial tax refunds on returned items.",
            ],
            # 2: ns_caldera
            [
                "POST /v2/iam/token-introspect validates active OAuth bearer scopes for resource servers.",
                "Entity `usr-passkey-31` stores FIDO2 public-key credentials for hardware-backed sign-in.",
                "Map `iam.scimGroupSync` enterprise AD group mirroring service to its v4 namespace.",
                "GET /legacy/auth/sso-acs handles inbound signed SAML assertions during corporate login.",
                "Entity `usr-role-88` manages least-privilege RBAC grants across workspace tenants.",
                "DELETE /v1/iam/refresh-family invalidates leaked refresh-token chains immediately.",
            ],
            # 3: ns_solstice
            [
                "POST /v2/evt/siem-sink streams high-severity JSON audit records to Splunk collector.",
                "Entity `obs-trace-408` indexes distributed span baggage and p99 RPC latency histograms.",
                "Move `log.coldSearch` archival grep API into the newly assigned v4 namespace.",
                "GET /legacy/obs/scrub-rules checks regex PII masking patterns applied before log storage.",
                "Entity `evt-rollup-19` aggregates raw HTTP access logs into minute-level error counts.",
                "PUT /v1/log/archive-policy sets 7-year compliance retention windows on audit streams.",
            ],
            # 4: ns_veridian
            [
                "POST /v2/pop/surrogate-purge clears CDN cache tags globally in under two seconds.",
                "Entity `cdn-acme-92` automates edge TLS certificate issuance and SNI host binding.",
                "Assign `edge.geoSteerRule` latency-based DNS routing API to its new v4 target.",
                "GET /legacy/pop/origin-health polls passive circuit-breaker status across regional edges.",
                "Entity `cdn-isolate-66` deploys JavaScript request-rewrite workers to edge POP nodes.",
                "PUT /v1/edge/compress-policy toggles Brotli level 5 negotiation for cached text payloads.",
            ],
        ],
    )

    tasks = [t0, t1, t2, t3, t4]
    audit_benchmark(tasks)
    return tasks


def audit_benchmark(tasks: list[TaskSpec]) -> dict[str, Any]:
    """Verify zero train/test text duplication and report basic dataset stats."""
    all_train = [e.text.lower().strip() for t in tasks for e in t.train]
    all_test = [e.text.lower().strip() for t in tasks for e in t.test]
    if len(set(all_train)) != len(all_train):
        raise ValueError("Duplicate text found inside training set!")
    if len(set(all_test)) != len(all_test):
        raise ValueError("Duplicate text found inside test set!")
    overlap = set(all_train) & set(all_test)
    if overlap:
        raise ValueError(f"Train/test exact text overlap detected: {overlap}")
    return {
        "num_tasks": len(tasks),
        "total_classes": sum(len(t.label_names) for t in tasks),
        "total_train": len(all_train),
        "total_test": len(all_test),
        "exact_overlap": len(overlap),
    }


def all_label_names(tasks: list[TaskSpec]) -> list[str]:
    names: list[str] = []
    for t in tasks:
        names.extend(t.label_names)
    return names


if __name__ == "__main__":
    ts = load_benchmark_tasks()
    stats = audit_benchmark(ts)
    print("Benchmark audit PASSED:", stats)
    for t in ts:
        print(
            f"  Task {t.task_id}: {t.name} | "
            f"train={len(t.train)} test={len(t.test)} labels={list(t.label_names)}"
        )
