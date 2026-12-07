"""Legacy pins: the jobs that deliberately keep a KNOWN-WRONG behaviour, by job id, so nothing new copies it.

A fix that changes a job's output keeps every finished job's hash by pinning the old value at the old call sites (a
hash-excluded constructor knob at its old value). Copying such a call site would silently give a NEW job the old bug.
So each pin lists the exact jobs allowed to carry it (frozen 2026-10-29, the graph after the code audit), and
:func:`check_graph` -- called at the end of the recipe config -- refuses any other job with that value: a new job
uses the default (the fixed behaviour). Never add an id here; a job that needs the old behaviour for a comparison
says so in a new knob with its own name.

Guard: ``tests/graph_hashing/check_legacy_pins.py``.
"""

#: (job class, attribute, legacy value) -> (why the value is wrong, the job ids allowed to keep it)
LEGACY_PINS = {
    ("LLMPreprocess", "gold_from_source", False): (
        "the LLM echoes the gold: aliases sent joined by ', ' come back split ('Hitler, Adolph' -> two aliases); "
        "a new set takes answer/aliases from the source rows (the default)",
        frozenset(
            {
                "EF2tj6XtWeBW",
                "Ej7GQgQQIMv0",
                "RcwT9WILq9uu",
                "k4pJURHa6tXT",
                "utrsH3mfFshX",
            }
        ),
    ),
    ("PodcastDialogueSlice", "clamp_row_start", False): (
        "a word straddling a row start gets a negative start and is dropped from the text stream; "
        "a new slicing clamps it to 0 (the default)",
        frozenset(
            {
                "02iPYWv4hMsh",
                "0rsWVibPdGXO",
                "1XazfGDV6amk",
                "1zUKi3rdG8KB",
                "2IJnAkzguDlx",
                "2RZl1H5mtqI4",
                "2UZNHhQH8B63",
                "2hLJCtMoCcJD",
                "2ySiQxxCQhdm",
                "3L7gNmvVRH8A",
                "3fKxnHMbUm0S",
                "56OUHATxcyvM",
                "5IUOfo5IkbR6",
                "5VmOYklJiZus",
                "5ufpeGN91Nz7",
                "6DACrrnEZr4i",
                "6O8piLvMNmRq",
                "6l5bO1dX1VNf",
                "6zCVzivi0wzS",
                "7Vw1v0dfTFck",
                "8Y4LnXsnUqUs",
                "8nwwSYxOdVlX",
                "8sNBH1agRH2T",
                "9gBllZxkSxYL",
                "ALymYSWvVeoq",
                "B0IzvKeVaaPv",
                "BJEnzoGOGZ9F",
                "BqaWY2SmMXY2",
                "CBydnFPtHmD1",
                "CIgHVxSoHiVK",
                "Doc8w5qxfvlL",
                "DvJMyZNMH3uT",
                "E60rLO6pIlcV",
                "FzUiXvi3WsK7",
                "GKTio4kEW6R4",
                "Gf09zuYCkPUu",
                "HVqPb3AnTRxZ",
                "IAQNnN6Fu6lt",
                "JVRvjmqKxuBv",
                "JqHOhT6E4a6q",
                "JtW59OfayCJZ",
                "KNedNkKljXB0",
                "LB2U3XVYceJS",
                "LVhChnua18Uu",
                "MSzIjCi8PlbG",
                "MZ7bguDEvpxb",
                "NKRP17TBMGse",
                "NYkqG5P1COcC",
                "OCwNoFGQ48ft",
                "OhV88bYlRRVs",
                "PKNIXvm320WA",
                "PWgpVuJn6J0K",
                "QDuzju9rCTjn",
                "QNLTUR7jTwJ1",
                "Rgdzz84170nM",
                "SBgBhNS6IqYG",
                "SUgNOM9R80na",
                "SbGUH4p648k4",
                "SjY3ahmQDBKV",
                "Syn1QQMzcQkk",
                "TDTEQtq8AC2b",
                "TPNVWqMeyeum",
                "TaGy0bF0IRND",
                "TlIitSp45ipq",
                "UUhyfZf5ZpGr",
                "Ul4plKr1RQfY",
                "Up9StkbWz138",
                "VKibjD9BdHw5",
                "WAchHMtpJXP0",
                "WIQLLldILrWD",
                "WS6vIDFXz9R1",
                "WULNeSKfIWmU",
                "WcRKoDoFwJMP",
                "WdTq2Oc31DlQ",
                "WiPaNfaw1LjZ",
                "WxgwscC9sZ7J",
                "X7Y3zXZaxkMN",
                "X80lzViTS7Bg",
                "XOf5i1HrJKIO",
                "XcpTFUFSPHxB",
                "Yaku53zqLS3u",
                "YiFDy4EQEVJR",
                "YnKC7TxWWgRS",
                "YzA7bLxaxnud",
                "ZuXbIVHd8zVJ",
                "aTnypqiSrnhk",
                "bDfALZIiqxiS",
                "cUB83WuVsZxD",
                "dD7rJtIeGOsW",
                "dESOKrAhQi1Q",
                "dNP39I0q8Uqd",
                "daRcAyo1W1fq",
                "dlNI8qhFRJ2j",
                "fwpFOWLCSFqi",
                "gknVt0DYi5Bj",
                "glppLT0jCWwb",
                "h6tSMH7CkV1t",
                "hAbXlAB4agG3",
                "hGkWoIl5GA88",
                "hR2iiE48A0rj",
                "hSWMwKKN3DQa",
                "huW2SaO6hSEM",
                "i8E6Volt0hZx",
                "iMxgJgbzN96v",
                "jpA87724nS2M",
                "kYATIPXJq9cF",
                "kajBuREnooRC",
                "knUHMOVF8c27",
                "lEwcACBl6w5m",
                "lNW7zjnrCyIv",
                "lQJdmtkSRab1",
                "m1OciWrxK3DI",
                "m66D3OYNqluI",
                "mytikxr57nqS",
                "nH0zmNZrzw9l",
                "nIuNyCY9WCnz",
                "ne9vjSamVVSR",
                "ntk0e0D67Gtg",
                "nwWfWwCUojWa",
                "ooBM8ZcOAXYy",
                "oqU2aGyuQqlY",
                "oyF2vSEtAKEF",
                "ozOyrV6pnm5c",
                "pHpuvHjPVQ1M",
                "rTrrSuiPTfyW",
                "sLPDJPywmwLg",
                "sUifGhwcJC6R",
                "sY55BgpnmrIQ",
                "sYkwWkWDv295",
                "shQ8eoHceJrf",
                "t08FakEtCza4",
                "tGSuu7dgExEn",
                "tPvAAGi1IgPM",
                "tYTx52qK0w4d",
                "tezApx1q04Me",
                "twhDLYhXn7FW",
                "u0n2AML4Xpu4",
                "uL8KNEQqBlVL",
                "uXkaOiM5IH2N",
                "uylIQM37dgfh",
                "v8Fu2P8tgTOK",
                "vLDNsn92V6uf",
                "wwTie1zVrZQf",
                "x97b3XLB1t3e",
                "xNZwdzPOGAFI",
                "xSZUjENohzoL",
                "xYHoRN5zbBs9",
                "yQVk0mtKx8NA",
                "z0hIRS0vb2GY",
                "zksiJJoDymw0",
            }
        ),
    ),
    ("FisherToMoshiTrainData", "whole_conversations", False): (
        "keeps a window only if it fits, i.e. 2.9% of the calls, not one row per call; "
        "a new corpus uses the default (True)",
        frozenset(
            {
                "98IFVP8879x4",
                "E6HnLS4wyaba",
                "JJi8ACF3GodT",
            }
        ),
    ),
    ("MoshiRolloutToDialogue", "filters_version", 1): (
        "v1 cuts decimals and abbreviations into false sentence ends and flags plural possessives as glitches; "
        "a new corpus uses the default (2)",
        frozenset(
            {
                "I9uskTK6Bl42",
            }
        ),
    ),
    ("KnowledgeUserWordsCTC", "drop_rows_with_failed_turns", False): (
        "a row with a failed CTC turn trains PAD over speech; a new sidecar drops such rows (the default)",
        frozenset(
            {
                "1vE3btcUzFCA",
            }
        ),
    ),
    ("MTRDuplexEval", "redetect_pause", False): (
        "scores the conversational-features pause cell with the old detector's (often empty) pause windows; a new "
        "evaluation re-detects (mtr_benchmark_py passes True)",
        frozenset(
            {
                "4I4XanPdIDIt",
                "4aJgrZa7DoJj",
                "57Kt4i299qiB",
                "98lt8J9e77C8",
                "EnKRbmMFslBS",
                "NM91cT8TpIzW",
                "RhawaakAFNUk",
                "svX1CQJ9AVVr",
                "wfL2U0eRC2O5",
            }
        ),
    ),
    ("MTRDuplexInference", "engine_version", 1): (
        "PersonaPlex on the pre-port engine (ring-KV off-by-one, no reset) / MoshiRAG retrieving once per dialogue "
        "with no turn history; a new cell runs the fixed engine (mtr_benchmark_py passes 2)",
        frozenset(
            {
                "1iKc684D7PO8",
                "3FiOMMAgAAs7",
                "7A2NgHtn55xG",
                "UvZ6ih2zWSXX",
                "mImrydfA0OkZ",
                "qgeC9LoTWg2g",
                "wQldmM6WH33A",
                "mKtYiFWMJWfn",
            }
        ),
    ),
    ("SpeechFinetune", "world_size_unhashed", True): (
        "the training GPU count (DDP world size, which scales the effective batch) is left out of the hash, so a run "
        "differing only in it reuses its twin; a new run hashes a count above 1 (the default)",
        frozenset({"HChMu04ogT3c", "SWboYEq1ncUk"}),
    ),
    ("PersonaSelfPlay", "partner_aligned", False): (
        "PersonaPlex self-play hears the partner 2 frames (0.16 s) late (each side's output frame is complete one step "
        "after it is sampled and heard at the next step); a new self-play hears it at the training alignment (the "
        "default)",
        frozenset(
            """
            00PkTixptONR 04Vd6f3mqna7 08CRWerCIyGE 08d0iLoFc9ly 0DD3d3LZsC2M 0HwjmmlX8mOZ 0UOcJu7FPhRu 0Yvhk9jblI2C
            0htigI1lrn0r 0oIjlHoRFnFC 0voAOQZBM6Ci 0xGnXeVFmmXe 1B1RSmNkH3Kj 1Buz0Tqz37YA 1PWAc3fOpNWt 1RXUDzWRVjvF
            1WPt6kZiR24A 1cwD8th9ru8a 1f18tfQ4YUGg 1ib0da3I32ca 1mUrirfUWjnK 1o04WnYXPZ4W 1wL3IdlLUKmV 1yvcBhmjvoKP
            2Eploj5SzUrP 2LXwKV8561bl 2SbXSbR26G6T 2cOnozqRDiqj 2lQ7TpShuBYA 2zMLXNP8yi7h 34EDaJfPde1j 39DGb4GMrEam
            3CrPaiF44UMu 3UUMeGcf19ar 3V39BNOArfr3 3VCupVMPALtO 3Vr1zSW0mQdL 3dN3AYe2N1AJ 3eGC2JqGLn7i 3kIvvAlk1QLu
            3sjZPEBJWPAp 3vx6GQuBBI0n 3wUfWnkwKjlr 3z0OSJNxWgOP 4F3GDUr4B3th 4GFFkhs1v36W 4GsaOx02GkpF 4KDu1g1Lt16w
            4MBIRUqOfJqd 4NEZ9pYw5BSp 4TYEQ7kcXYZH 4Wx7MGlbkpmh 4X7TZlV1cC61 4XdVzacDT7Gv 4dlU2ZmFpXAX 4jA12656M9me
            4sZYaPmUHFa9 4w8VAFJ4yo8X 4wiF1rI5jmyy 52EP2wHBaNsT 52dQzysW0Vg9 561y7zMpHB4y 5MAF5dJn4MPX 5P1oUXUMYzsP
            5QGnoEZ0ZvEG 5SZ0alzmiK0N 5Uc8LL4Ikif3 5WW82IKr9mIK 5YdF4S9yi9Nz 5hLCPvBCw6FK 5iuaUN0lYVWj 5kCS9QzzLtx4
            5rtogoisq4zi 5w1PBBZA8Xvi 5waMFJuSJCB5 6G6MZlvj5zAe 6NVh4q1ON1SH 6NsqHEyQ99ua 6PLsGbBHhx8o 6RF0hGpPJJrn
            6SVXpoafKxgD 6ZsW2QZI8H4X 6dUpFyK1iUZ6 6iandrV23a2C 6oYZ1JIOMh34 6ouCgNvYdbCF 6pJiM2k3HpZ6 6r6Q62btqcxO
            6wFI2ftGPgSj 7851mXP0Rsi9 7JJKZJcUn8NG 7KlT3HnnLdSq 7Mrr4G12VXBW 7Q73A7OIF0NL 7T4viRunfLbF 7ULTtpWyYN0S
            7YIrcSNJCNDI 7YudJk0OHJrw 7aAM1E6kRkaj 7asYDlGs1Wk8 7bFhfp5lBktE 7etXor7HLzvg 7gBdSaWkxApR 7mPorCnqjVE8
            7o01ODnRwme8 7rHb59lvYZbp 7rIC0mRxhkrr 7wJClO8quyKr 821ZZDAUlrTR 84uOwxDf19LI 8HphUoygsz5f 8Iqz7ErWxJ1F
            8XWqBxgPQkpQ 8ZLBD9CAztLW 8bprH30fbLJR 8ecQaujUaBKu 8sU7d7vcDbwr 99DUIDaoj6UG 9DeGdmMEBf2K 9IAi3FqQdAme
            9LlsjCL9fa6M 9ME83NxKktMZ 9OiYshbOIJ40 9PY3DMisigPd 9YH8CiCiqTp8 9c34A4HQyZSH 9hE3I4ue6stg 9iE70JOj6aX7
            9kGHGs5ZESsp 9maLUeusHaFE 9psXk0ScUanT 9sNSDCzRPz38 9se4jq5XPZd1 A4KxGcCQFxVZ A6K1odzrNXKT A8N77D6oBR8O
            AE3fL806QJwN AE546R46lqRg AMrrs7WqSJ3h AQbN2KcJ44A0 AXSXC01Ml3Rz AgxEJLtmZG8G AmijB9Yn0pdn B6ipHMlRiByJ
            B8DWE6nmesx2 BB8GPuIJndvB BGuNDGQwvGJW BNistMUR5j5K BQQQABxFrM8I BRIgS5DLw1CB BUIghbrzoYaD BZWoI6aT0rlh
            BdEER3rkii22 BleuQa0sbGEC BtUrK3arnxza C3O7Erbv5YmY C3lRehQYzVFD C5qvMugwH8sy C9zcXe9dGEA2 CKTRD0MQk6d3
            CKXG7FITbyNI CbwufLCzJfq2 CcMpnd8xws68 CnqP99KKIW05 CpXXNyV54RMs Cu5OsIFKnJoO D1lAB2DptVLM D6w3v81CcdgS
            D9mVz5aFjQWU DBbfzLMZa3Mo DCZHwcnieS3d DDIIfgYCgfzI DEg5h6mnO54Q DFG2FYiwZhpM DFbxVhgqZz0U DLeC3Z0uwE5Y
            DMXPdYRDo1Lk DRhfQl9Ghvp6 DlZpuhsucNsJ DnjedzDjTssp DsJ8y1AYP4Nn DvvStswfuTWe E2trurrdDUMY EAVCDTzFygDT
            EAdY0g1kSd5g EBFNKkYo3JE0 ERNUtrIl1v3n EUhSN1Ur7NvE EarbqPmfDsdu EfwvBHhffm2D Egz3vxCaAqX0 Ei5vJuPN1gqZ
            EprMdpm0IYYO F3aY6kRLqtDD F8lhN33n14ld FGwr1P9jDB2q FTAB3RUyHqy3 Fj049pMORNzI Fp7KX2rInjD6 Ftb0OsxnsuGF
            Fvpj4uMGfca0 G0Wba8wSPUdV G1L05Ypo1jzr G2inNicAFogd G38LLmQrhSoL G7iWUs7tlOVa GD2yYuju1Zaa GDLre7FQARUO
            GKHcKy09jiU3 GLLk5AoQTq5b GPCHRce2e7FV GjXQcIib6f3c GpcJzHhkGnYk GtVkQCHZ5Lj3 GwTSAFkZj05v GwYZ2twyi1sW
            GwrKqISY6ymh Gx2aU3V7apK9 H0QynCFlTNQF H6yS6gMdo8m6 H8G8rYsAQqQT H8nuscVMBahI HE9SmTUPaRJJ HKGX3hOfsg29
            HNwd1YOCenhE Hb1l25Z9PZzE HnC0SIv5g1yj HrNQoIzcQNFN HucnpGBYHg0Z HvPgw5a14n9T HxHyyZWJ2Cxo I5st9Uexx71M
            I6k5FD2f7rnE IHsKSi6Uarzx IJK5InEJJWGo IMcejpAkXhiy IUBPrPFagjEd IVE53vKD3Yrp IXn11zz1UkUM Iwyt8i3PIB53
            IyN7YW9JVsxI J0eWUFvBJw6A J2jHfYPaFA7t J3vvx7bB48MO J6LOtCd0FPHu J7hBLDKa4bFo J9OiLMQmrsks JAxs5gkg3d8v
            JBOrR0tdW010 JFRJ84gWea1d JPkRcmUI8Nek JRB7gVxwrGot JWAPSmtGjIAJ JWL73gezBTMy JWMNQ1eRpa8v JblQ8irxasoU
            Jdzrc2JI8HZU JgQ1bWHeJQdE JkbAvGiT9TV4 JpUNhY9jAjFm JsIDKNP2bskE JxEOy5HQovVJ K8F6tFUPS7pK K8h0Jpu18Ve4
            KAktuaO6g1jE KGcy5fFnpbw7 KIMqTCs5NUos KKVPrNOaFBKk KPFsBoSYM6SW KWXQCPc6bi9G KYULruFaChKZ KbSJOUAzxCjt
            KsvE54Jxr0dH KwtNwkUIc2Nv L0mk4NtXJidi L2JMwvMxYF4f L2u6l0ch7Z1Y L41fCOlYVh2m L6ORZE5Gee6O LGfUPY1yUkhq
            LXRVo1UUsMZL LZgpJ3KrwkK0 Lc2pHE5US0r7 Li2qumXYo25Z LmdInlsmYX5j Lo9eLcZpm6y5 LxCzoiESZVQj LyBbIXC14oFH
            M1l88sQCIwUX M5hb2QTwnVs2 MDlI4tHlP80d MLhIlfTN4d09 MNeeXAPnV40L MO138a3HKzZO MfpNKxNvWxYQ MjnLAO8GVkrQ
            MmZaZlqQ7H6K MmtO2Nz1uiIl Mx6OHKIippRG N3Di55ENsm1q N4ifwa3unsbq N4sfuqinf7QC N80VGdUhxAGD N9PmBoHA0X2q
            NJZ2gu3yhy3G NOKzYCXHCOcQ NjdySpl6jI8J NtPFRPDnlP4q NtcPzM9kUeeB O1DQypWA5zIb O9jwU4wpenqu OAqpbSBvndce
            OFTPDaxF86i9 OK2BkspMVajA OOE7NYvQiT8C OTn10xLJ3OWD OW9n9q78aeiG OWZu0o7JdieL OWnRBGGleUHF OXEnXkWAuvfI
            OY0th6F6sLKE Oc4ALrc5X2f4 OpoTK3ZQeD3E P5g6FQhyyby9 P6tj0y0y5YCz PcOmbCD7jMUK PdMYsxjyC8e7 PnenQVuFhZue
            PqSyJEKR7eR9 Pw6mP5iSXGXU Q1eQBmt39QBs Q2emoyCdmgyw Q619nk0uQfeI QECMcA8OGAAJ QIdJExKwbIwh QRUyVITmkXbZ
            QX9BCNiA9XNf QemSj4696BLj QgkSUFuZBc5e QlcgbQWKJHXD Qn4XN8ZTrH0f QoQEHRGzeZex QsIL914HYAKK QsJ53W2Gi41l
            QtubCNUxrAnl Qvcnc9LLKwbT QwYNOkWBOkqC QxXpK2ZG4Qpw QzzcAsEIWgmc R0p4aPDvy3ot R5IhcCVH0MYu RClhgwZR5oko
            RICTpj43lDLR RMy4BPn9yl0U RQFVSWBcYhQ2 RcXcmtVQrSVg RddriC8wGaeC RitHLKNLA8cC RjBpC9PkEj0c Rq3dVRQS7uUl
            S9t5fuKm2Viy SIvLdZzx9TeB SLWjmzgjejGe SRRzmoLJaMxu STbSaUUAcyiC SYypjYDdps8Y Sj0eyLIadjgH So65OKs33Tt6
            SscLZDhwtGWu SwoBfZEyqtGN SzfdBgeopeIZ T9me4Pd7Y73j TAAX7x9d4K0a TFfNHF27n4zr TFpQHPtBbcUy TGLyCvVJMoy2
            TGQ9EKBZyukw TM2J8oFLwvic TOJTiglQYoUk TQJ7C1gxCD9t TQN1EvipZbj1 TTS7PZ0H3T5D TY7d4OuelXFI Tnf0bfSFHbCM
            TsqLN0VEtMxk TuznEFTfU987 U7iJVsQusMFY U961oaPFGs1j UF9VjYOrRnGC UHSexkMt3xZ2 UKHRRfqouR0O UKzeypefehQI
            UNQGnICgf7FY UR28iA7kfpGo UXfrM9q0ovEj UZ5h2M5QnJnz UZXbjrimOEub Uf25kg2maANu UgzPB0kiWxjy UiC8VnA2Zw63
            UjHkRwH2cxwN UlZux7Fbr29n UpFC2mSbtsMJ UrXgI7faUulX UsWOyziuCxeD UsxJ7rcsQ89P UtncPzWrbCL0 UytF31qGqC5d
            VK4KYsoorCXc VLncXUm3Qtd9 VMs2NGyHSeRR VTOlP43s8gZ3 VdcgovR2BnHT VkWCIo9qsdPt VmJTmUI3Ps0n Vp0wpoZWPDK0
            VuAqgjbCxkuF VvLT1OFFZGQ8 VwAPVXjqP7NI VwaKll7qCosz W3hdjwRN9kqN W3uG7JkfL83E WCTTw5dTw97j WEDwrc72h7Yc
            WIDQ90dnQ0SP WJSxFeAJr3Nc WLnN7XjLjobv WSedVeGEhROb WTbG3O3KZHcK WYDCVoN8K4jt WYUktKKDyF56 WdSOsLKt8C9x
            WfZTn9VmmGtN WhVlF9LZDtac WmgSWK4mh7w6 WyqjlP8FtfUR X1ulqHMf20W2 X2bq9Vp48SQr X5cLRzam9Cfd X6E5TKpIrtjf
            X7EasComsYkr X7PfpApxopmY X8ShFDqKemBF XAWt3UP9R7u7 XDFQ8yc2zyaY XQoglV6sFnqB XYDwV7h27sp0 XYuSWPkgmNXM
            XZzpeCQDl9mz Xa5FYa4e5Ff4 Xqg2FKuSEYgZ XrPQIiskjcym XsQgDBBNry0q XuVPSUYCKTbE XvWaxy37gMXm Xw7w516uwuri
            XydL6LROs48d Y1SzsDnLAWCS Y6YmZYFfhKxt Y6lSJH22URPZ Y7VJkL4QeI2Q Y8wyS8iwlZl4 YAc2Eh9ZLMCd YBqgKvGsEZfC
            YFcU9K3BJSV0 YIf6jHQ6Wjy1 YQhREdfBhh3X YT1N9WaIw01a YTS5YXpfft9E YZKFOEHZJx5S YdOZithTW8VB Yx6IU9jNOvjv
            Z37k46vf6MQh Z8kmeASxjWoC Z9E4qACoy9Ru ZAPr6pmP0y7U ZLiRLUZb1ZLW ZTq3OljeMyw4 ZUuQjZTfok5G ZYXcfMM8yFRg
            ZZsGNyGB9SvJ ZdcdocXgyRkS ZiHO2Fe23cW8 Zk0D10dcYmc9 ZoJF3wAJX6tw Zv7eeXsVGno2 ZvoPw58PG0SM ZyiqkwE0kP3y
            Zz9VchwZPrJY a6TmDvonKgJQ aDahV19r7pbc aGUkqOEUiLEt aI0RGkhirTit aJhmyoIRk1Xv aLuFQtDFpGTl aU4B1EZuXQZs
            aZBhkCbUgfpu adi0xYSCro4Q af4usZwnWETz afdUnKqnPQw4 ahCDMH2FbecI aqGw0fNAmCKe axTTszAdQkM6 b0FSIRaeRUsf
            b3Pq8a6MjcwN b6qpObQe0dcp bCGumsganH79 bCTIDneVzzAu bDlNEJUixrRJ bEyylqzoa5FD bPRXJxjDoVMJ bRsfzlzq8Odh
            bfFgRO1fRDd3 blB32LHRMVkJ boPfOcm3ydcS brtrSOyE4qWc bu6b3p96exzs cA1F4oVfVWfG cNYOBxZmN5l9 cXlQt59dBMrm
            ckm6SSpApwAn cqcrTx1R7ycZ ctIKoAtaXJvp cy1CJwkNWLLm dCBuHW3notCe dDzIdzcLBWdY dFmMU3kMroea dWCh5lIKHFR1
            dcgoIwnijqqn dkOwDTKRP0g2 dla1ZeAZueHV dojCYVK0zBaD dvgKgl8vLk0b dvqmu7amFCos dyEhlBg303oa e1Oo9XqiVkTq
            eG1GLBGHp1iT eJJGzfZ89oqe eMW7i0bXC8Uo eOviJnDhNl0V eTaacsERYq29 eVsn4ap6lTkx eZmVwYOVNyuB ebYuZ62ti06g
            eblN57VMD6jK ekR97WJqXo5E ekmj3my2bxzs en4Wuqe9Ti4B eoPf1v5GTTV6 ettbBdvEqrc9 f0W6GXNdat78 f2LTEsCz6s9R
            f54f2QOKgCBI f7MvhLjy7Wu2 f9Ca2BFKgh9b fFnLIuBoHidI fJjI1kTXIJgI fNQa9x7kmXre fOPqA19bwLkR fPiNa66hahW3
            fVEXUpquamMF fc3XWTf8gXt3 fgbWFn19kIVd fgeF8uLGz79S fgxranP6pL54 fqsVJ5IHC485 fw0s9jO0TSin g9hzg1XPJEmg
            gFr5g7swkfzZ gHs16qRRMAaR gJCYAo2Hhcd9 gZsFaOPyL2tx gaON6xZu4uCO gbFEg8YejaHs giLcvaX2AWfT gjUxtvJv2M96
            gr9DhT8X6laO gtRgqt114fIa gwMrhdVooqLa h00WND4N3p98 h04jnxT4NBWl h2GYRmPVGUKl h3ZGf9fi50nA h7kS0Zj0XWMV
            hLzmdGJnEYnx hUukjT2uJYN2 hYNUJsC4m9nI hdh1Jj2OwOsJ hj7luEpfCrfL hlHlLQ3YV3r9 hqPONvHjhdh0 hwCupIeDEa7U
            hyAh1bfFzTzI i2Y7dyMbko8F i8slgmIdsYpo i9q4UqBVS9ZJ iCim1ixPlSSv iCxu75X0hCpj iKASr2JfhDCu iKVfGnne2z5F
            iNdAOYLY3u4c iYma82JCIAKI iZBf0nYbmDI4 ifjeiZaOmhCB ilymSxNG4rqZ iobDcWDgRpOi irpCpj0n2FNv iz3E7A4OwQsQ
            izCh5UkFk5AO j2Ilkr6XrXNP j4NHKBO7IAka j4f53OcmyB2g jA5CfJQ2qfJV jAzkfQEjGKiJ jL9mV1YhVHQe jasD83B8m669
            jhFPNUh6i6pM jkbOHhNV6PqJ jq9x3gx8OFq6 jsu9mXDoA6hm k1TOuDypvQ5q k99VMkhsVIsM kJZTSXKgZH9S kSqdG1pmxYNg
            kVkJPSR1E7jd kXHavJsr3U9f kYazROwbPQJO keeBhPzcpv70 ki4byd9KLAU0 klQhvktkBx8Z kp6LEeO3xbDR kzXDTbwKI3Oz
            l39wJIwPaEbu l4xdNJCjMmVi lADDZG94Y22I lB799DmiG6bx lMtpXhklRgNs lQj7ARuU4BFp lRqDmbuyn8pQ lcDhrMetFbZL
            llK8Yy5Bcz6R lwKhcasMTjSr m5O3sJIm2GOl m7GvUnuFEP2k m8lEZbmFa8S9 m9gMzJFOxFgy mA1LRm0CT6AF mALBa0bx9iw8
            mJqUO9XgAo4x mKUVCnVpojHI mKq0xp9Q6dzI mNezJ90Mf7Vr mNwdvMBSQjmZ mPCsRsXxTF5k mQOByVVrvjyr mX6RSZlsXhU2
            mcqcE5gfdXYl mhMnxhTwUtmu mylceuYPGj8i n38bh97y024G n548TxgrhvXd nC3YflAvvC0l nETcnYnRJnGi nKRPyRk6hAUw
            nNgCdsaAiQp9 nOBmgKuMoPD1 nQWK8gEE2CTs nRnUYD2TO8rf naq17e5Ewy7f niCHADyUUD0z nwrZc1JGU6Q0 o4D82BLv3rX1
            oBk1Wo4PnsJi oBy8bcRo7N8S oPHdOB3XWHcz oRbj4ELfSuY1 oSzXI6jSMqmD oYz2edX4B4Mc odnCa4W0SJ5q ot0MKovajTJv
            p3kcQbgppbae p6eEoPFZUpAX pBXlYm385Vhp pOSNnpmIl91G pOXAMq6ruHqP pS0SrqISXwgi paKoT1EP4XC8 pb4e4IgaOM2G
            pfow6eI3VBdY pm7rRtZ2NcFM pvKe77He0LNq pwRHIBBiOe4y q7uB8wMVlFag q9mwY9RNUbpU qA5aJ5GFVQwZ qGCF9ExckCG1
            qInBeAqOVT61 qKuLrLHkZRTF qPbR2nzvnsUY qTsJYSoPqYXv qV6LRg4qol5F qVNV6fvuocS5 qX6kVaSP0aKQ qc2nSjiw7qfZ
            qf0BYz8dCmN9 qsbsKCB6NKnR qyNdh5vGh6UC r160wAOrZd81 rBVq0PGvDyp2 rDhzJ66CxvnN rDt9fyrdzHpv rEQo7wZOqt8O
            rPWCpy5WR77r rcaprouSLqje rclN7dJAQduN rcv2DdOGYWsw rgCe5tzboeQx rit7HJytJeRQ rqHbf0qgF0Fw rqqwmVfxjo4B
            rxoPz3gsqSBO ryKGD2uWgjzR s3sX72nUXklh s7j0e0mpqDtl sCfmwxdNqt4M sEsn7f9dzhJ7 sU2vhejlSZTf sXzaPycFhqIt
            sZfvMZrcpKdC sdnStGG0C2or se8AsUSyRGam spjsVsBA56gQ stsQLMUCFSsR suIfKvygZI5R suKOWVekPaSr svC6XhGyiUU0
            sySjsdEcfiBf szYsyneA8NQg t4ci4nfnFbsw tEATrlI5RWk7 tJmxQHSgL9w7 tJslPry7QaRE tMlxE6hWwdrN tOdpP2Xan9lz
            tUYMCVzIIadY tcNqqEtmIMxP tgqIDxFGDv7C tj925EEQ70Yv tmugNJoYWWlD tnCHlzEDVPiZ txkKhcO8roo6 u2TyXWHmhoxP
            u56l4mPtRFks u9nG9M7MQpn8 uCAknc7EiqMW uCEogNsVaIN7 uHCqDyFTLbeE uKCF7A6a3AT4 uRfewg2fBoKz uYnfcLuV9aLe
            ubPQbIHcWiWc umKBpHslqqJC upcahvvWOUF3 utHFbuZRpknG uuZdxIwOewRY uvGhC86Egu0U uwGrwbyArKC7 uxH6p4dTgFXH
            v7Mhz4uFwUCf v91WxtOSZFVH vKPoBouMkf8u vNnVQQfTiM1q vSZnHUKjjg3V vVbNvM88DL7x vdF4wXvhWSWZ vdRKdvc8mzsr
            vgY9KbgZYGTZ vjWDv4pAboey vyZTLIfeaAOR vyxlu187TAEo w6jCNPXcoCnE wCCHlGbV9tgv wFIzyHnFSWZy wG2QHqGmTgcN
            wI05OvVmK9BI wIIqTpHYzVKh wKffEUZKSDuh wKwKdFpc4eqm wL2Yck9ThfxF wOC7LqMHLChk wWBInNgemXvY wXI2iwa4hFEa
            wXlbAV0hE6wA wzQCBu6YLuSn wzvVKoFDA1W8 x0Jzn91z1ASY x1psYrZJ0Nvn x2HYxJv8i7ar xEQxn77Ybgfn xHKKiLCZ48jx
            xKaASV1gB0Zb xNUP5eaeFOUl xNWFeObZFe3P xPkHNhBwbN7m xR3yrvCFrwun xSs16uSdtPo5 xUYFKmgBZjJH xWyd7VEE45cx
            xXoxaz0QucRd xdDWZOF4Nigr xfTP0ExjFdsN xwyPL8p9RC2m yDNgooXo4CqF yDx0PePa7Qv1 yE9JJVcPqUtn yIeF8iZxZilb
            yIfWfsnPV7qf yJj71se5guQU yQu4SQyx0DB4 yWFosiSV8c8X yYxDvI7tUdVt ybG4Mzq80Cv2 yc6OuhVa4T2Q yfa995uuZ4Vo
            ymD8UKRQzkmc yzShNScNOUrz z3zKwgcZBc3S z60uizmM1Vgw zAu9437ChxHS zFA94IjaNmkH zG1XCWfSyniY zHPDbde8fFCE
            zJEwVIEA9UYN zKIn3zOqN4ny zP0g0TWyyvSv zPUv7Eo4PEXL zbZeRryTVNLu zdkaCUnHYd4x zekMtxLrgj3A zgh1QADTKNMR
            zjGCGcTGdzQd zjjO3sUOA8g6 zmfP2qiPgTMg znHcEvSvxGTk
            """.split()
        ),
    ),
    ("VerifyBroadQuestions", "max_llm_fail_share", None): (
        "a failed LLM call counts as an ordinary drop and no failure rate is checked; a new set counts them apart and "
        "raises above common.LLM_FAIL_GATE (the default)",
        frozenset({"FBzh3yME3FV9", "LWnk74m3TAaU", "ZGsBCWiY15hO", "mLgmG9oVb0QS"}),
    ),
    ("InstructPromptPrep", "max_llm_fail_share", None): (
        "a failed LLM call counts as an ordinary drop and no failure rate is checked; a new set counts them apart and "
        "raises above common.LLM_FAIL_GATE (the default)",
        frozenset({"r35k7453podW"}),
    ),
    ("InstructThreadPrep", "max_llm_fail_share", None): (
        "a failed LLM call counts as an ordinary drop and no failure rate is checked; a new set counts them apart and "
        "raises above common.LLM_FAIL_GATE (the default)",
        frozenset({"qT7Hmtu2LP6v"}),
    ),
    ("AudioJudgeAgreement", "judge_version", 1): (
        "self-play retries reuse the failed call's seed, 3 tries per call, no scenario counts in the summary; a new "
        "job reseeds each retry, retries as often as the reference graders and states the counts (v2, the default)",
        frozenset({"1icrfp25PS3n"}),
    ),
}


#: Pins that concern only some jobs of a class (the value is right elsewhere): (class, attribute, value) -> predicate.
APPLIES = {
    ("MTRDuplexEval", "redetect_pause", False): lambda j: j.dimension == "conv_features" and j.scenario == "pause",
    ("MTRDuplexInference", "engine_version", 1): lambda j: j.mtr_backend in MTR_FIXED_ENGINE_BACKENDS,
    ("PersonaSelfPlay", "partner_aligned", False): lambda j: getattr(j, "family", "personaplex") == "personaplex",
}

#: MTR driver backends whose engine was fixed after their first cells ran (engine_version 2 = the fixed engine).
MTR_FIXED_ENGINE_BACKENDS = ("personaplex", "moshirag")


def pinned_or_default(job_cls, attr: str, legacy_value, new_value=None, **kwargs):
    """``job_cls(**kwargs, attr=legacy_value)`` if that is one of the pinned jobs (a job built before the fix, same
    hash), else ``job_cls(**kwargs)`` with the default (the fixed behaviour). The one way a call site that once pinned
    the legacy value builds its job, so a NEW job from the same code never inherits it. ``new_value``: the value a new
    job gets when the class default is still the legacy one (None = the class default)."""
    legacy = job_cls(**kwargs, **{attr: legacy_value})
    _why, ids = LEGACY_PINS[(job_cls.__name__, attr, legacy_value)]
    if legacy._sis_id().rsplit("/", 1)[-1].split(".", 1)[1] in ids:
        return legacy
    return job_cls(**kwargs) if new_value is None else job_cls(**kwargs, **{attr: new_value})


def _value(job, attr):
    return getattr(job, attr, None)


def violations(jobs) -> list:
    """[(job id, class, attribute, value, why)] for every job that carries a legacy value without being pinned."""
    out = []
    for job in jobs:
        cls = type(job).__name__
        for (pcls, attr, val), (why, ids) in LEGACY_PINS.items():
            if cls != pcls or _value(job, attr) != val or not APPLIES.get((pcls, attr, val), lambda j: True)(job):
                continue
            jid = job._sis_id().rsplit("/", 1)[-1].split(".", 1)[1]
            if jid not in ids:
                out.append((job._sis_id(), cls, attr, val, why))
    return out


def check_graph() -> None:
    """Raise if any job in the Sisyphus graph copies a legacy pin (see the module docstring)."""
    from sisyphus import graph

    bad = violations(graph.graph.jobs())
    if bad:
        msg = "; ".join(f"{j}: {a}={v!r} is a legacy pin ({w})" for j, _c, a, v, w in bad[:5])
        raise RuntimeError(f"{len(bad)} new job(s) copy a legacy pin -- use the default instead. {msg}")
