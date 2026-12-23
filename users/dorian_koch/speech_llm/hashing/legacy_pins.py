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
        "job reseeds each retry, retries as often as the reference graders and states the counts (v2), and passes a "
        "bare-string alias as one alias (v3, the default)",
        frozenset({"1icrfp25PS3n"}),
    ),
    ("AudioJudgeAgreement", "judge_version", 2): (
        "as v1 on the prompts: a bare-string alias reaches the judge as its characters; a new job passes it as one "
        "alias (v3, the default). No job was built at v2",
        frozenset(),
    ),
    ("LLMGrading", "bare_alias_as_list", False): (
        "a stored alias that is one bare JSON string reaches the judge prompt as its characters ('Also acceptable: P, "
        "e, t, e, r, ...'); a new job passes it as a one-element alias list (the default). Pinned: the jobs submitted "
        "before the fix (finished or queued)",
        frozenset(
            """
            0DbLGG8w7ymJ 0FlWYAjV6HxU 0HUJKWfUijzI 0XWfdUa9RJ5b 0aJXFZMHEIAZ 0peB7pNpElzA 11vfWOUJKTNi 1CZBjLv7wEks
            1VQm5VNE2fd2 1Wsq7QaVJkTz 1a3e55RQOntK 1ekAjMnn6lSf 1xQ1jNWprqOM 1zjbjyVBUJZk 22LpyPHe68yf 24ijo8WwcTWh
            2CLhWgCJoGkH 2HgzmH1JBIiB 2NhdimgFiwcK 2tepqJ1nO8SC 353JyoCNEe9i 35dbgDosyXNs 3CcyhmNppgmD 3IioLurz8v2q
            3K2QWwt5Ft7O 3Lk84zz66o4K 3XH49HgIbuZn 3YZLTth8s7i6 3cx4dhQm1kBY 3hbDoVicIcIX 3wFgCDEaCDcE 3xaXDTw6ZCNF
            40ZLacJxJjGi 4c3hAIk9ywNK 4leKO5vg7mJL 50IGcOz3l97Y 598nGYHpt3MN 5ApsUyQPdgz5 5BaWO43hGwxv 5NEbLNnBVnv5
            5TBzyTbAIBuH 5dyk7xfL23Vi 5rXBjwRtseHT 6rk7FAmVqtuF 6v8WUNDCrMez 7CBDMAnwJVYg 7HU1kS1pC9vL 7O7S73W84P5L
            7h7GzYu5AIJN 7l36WaJDYeZ6 7nmcUFPh9QK0 86SEFLuGbQty 8DxmN6TvmOA3 8V1clxyyYDNj 8Y0MuD6o7zSM 8nAjLG2cWfaX
            8xmU1abmV35L 8zgTN8kmpQke 9GDq2BNOaxiz 9Zqm0gjCNQbV 9iIUkxhRvHBI 9iKQizuDc3Ym 9vcuuXVPHisL A5pqyiARihXI
            ASaABCBzA5Fj ASjCRd9bJlvU AZAMNFFkPX9X AZPLkdnVpIJV AbpW3YmoSdLg AcWsk7AFTS9X BGHCwJFbnazt BVYshg7ufbNR
            BVikIq10ICj8 BaMxgYo7qYGZ Bg40CNyG8jYy BmPTVg5PzTz7 Bo8ci7xs9L0b BqXDxhxvV3lf BvjK2CjTwiVh C9cbodHGmXnb
            CA2n6Wc1R0gN CDYZtlzjeAHm CDuUNIlmapya CJD8IU2t781l ClbqIhqEPMtu CweHoBcZrxz9 D0JyKmGfjujd D7LzoGQyXtSf
            D8evog2XaVc0 DAurrG6MvLZ6 DG1QrDf4VJ15 DGCQ1D2Uh3wN DMivsXI99C1b Dcl3H9bGO9q6 DguxpvYMgVLO DhFydwuNzdmN
            DzK3KMZ1KvMx E6CgUruQWbMQ EAp4I32UgFyB EHO7cCC62hNo EKA6feFldVJA EMQi9ZBFULwd EfQN8ubizXaW Ei7BtShnf0lY
            EioN76g1KhEo EpzmAxWPpF1g EuDrGHIS7hNE FODt7oddazNU FRusAxI3wy5T FSId2rDeTgjL FVnBHj7CJO9k FdoBw2E4wBzT
            Fi3018P8WAEQ FiPvI4P8OLw6 FwExXjQ20sN1 Ghd1pA4g7wBf GhqYHqDXVWKe H7aDPMsOt6wc H9ZHEqWFGnAS H9vZNjRSag3t
            HHHLcrazYALR HJrZPji4jXPe HTNmOjgvxXte HUVz2VgYaKUQ Hesid8ih8GEu HhhXLkVYVzbS HjRzEa0hAyMj HtEIRpPXCt0b
            I4TFi5XlL7rr IAEv7uuvXZty IB3ws80waEPe ICZ4HZ3qgNbn ISPLWytKr3az IXjOv8rT4rFO IZCilKsT5tAq Ico543iLLyTd
            IqaBxZhV43eR Ix2HwRWbfPqM J44Dt3NVgYOp JB2MU3DLi02q JCAJhtgRpeEz JHs5ChDfDMZ7 JIC9xwM82luR JORp34GO6Sqr
            JOfnZcYqiMid JyCeVwnfJaIv K4pyYIEFY1sB K8aSqVbQQfJb KV64DJpzSqQO KlzOba4xnXue L50A4VdmcrBV LD4zlYCLZESE
            LLwH3Ggl18Pi LNs6VgzERO61 LSc4NWT3mRqW LTxhniuHLeLp LftcHmsgwgo0 LojbsfRLZ9RH Lt2rbuPFVSf2 M7XYd4cRssG3
            MCRQ8IIAGjlX MWYRSsWm7py3 N3nUedjWxTvu NJVO2ynEeJ8D NNCmL2dC8ofG NSbEhypWAptr NUQNcmfZqp8v NWIlhE2gjw7C
            NiYtWv5cUGdW NozWBC7YJ7bc O4vZZFJmxJuc O5tgL9i0KBBb OCC1OxPqidCw OLKPtGwjrTDm OTbgkm6CEtiG OhMC7fh2oY3q
            Okldw2jA2QOh OmuTeT86JZDm P4AU0LSQof9t P8EFOdJRNAun P9mGmtEE6gu5 PA8UwoamlHcZ PBjyyC4rKCR5 PDeyppMxDQFc
            PI9X2ZgeLvEP PRsBYYOoFMIq PjY7OcnN81qj PqQG1jxfXoeu PrFIN36lmO3E PwFsw1luPUzT QEyX95Y2KRlE QH0AIyiwsrFF
            QJleWkQ46Y7W QNcvbyd99V9W QPKgM155dchB QS3sObMa1ZV8 QTnHDjh1Yr2I QducyI3cSr4d QjzaUf2mTdVS QwBuyWwmdvvX
            QwlYGCrilaw2 R5wOBzXaWzCa RJ7ldKKusbDA RNOzBUrYznvA RRtxmqlljr36 RYsdxHcwqxqc RhDHcih6S0x5 S35FWEXEyuai
            S9Io2cmo1j0t SKivuRYju9Kz SdNwxXjVXdT7 Se2vJhDHdgz1 SeDgQMJB40Xu ShBH8Tz1flxe SlKHwVXSZKFU SpZxeTrmcGPf
            SuzR3bFq0syI SvPDfEWJzu3N SxQaLVtE4yH2 T0Iv67yzBH14 T7Yq20PMOYOc T9flTNXUTuzC THVsV1EnyG5J TL2YdSl9R2YT
            TaWhr9REhUg7 Tp0uUb3fw2UU U1B8lE940p1A U1yXmwdJK5dx U6OPE3FdAhqb U7iHqCa0jO0R UEZ8imzt3SOG UOcXR4ox8LR5
            UQvJ8VHvhUX1 UVSEZBfDwqyN UW1QUrkF7zSI Udh0kfGi36pE UeyrWIOaPU4d UopdjLPNyQty UqsPYjQLMu2H Uu7I40JR3tkr
            VCtSca6GAwAn VKpoW1yK40Tk VcHDBp1M2R37 Vd2cYJ8QlNOd VhaiHbrzFy6h VlGhY6ifyJ3h VtAW5UTJUJoJ VteinLkzjZkm
            W25YMCCS3q9Z W44ldGrwoOnB WG7YlVHAPcPf WV3IyiKc45cA Waj30lNqTxY6 WpFOWKVTumoa WzkpThgrIomM X3Elf4RhMhji
            X7eC8Wiy6WMw XEEO6XGJpjt1 XEZ2vV0ce0ih XLBQUL1cijqQ XfnsD6JoURbJ XkH3qf0080Mk XuJlweQpUKQU Y2EtyE0hNXbp
            Y2Fx6U4f2IR4 Y3RtuFyOKvMW YC8YFNLE43Tw YCU3MjeuLkfD YNV1YJToCMoE YY9wzZlzc8yQ YZ92jMrZ5wHf Yfhj7vduxKhd
            YyuBcXGiDtyZ Z5moCVQ0UK5w Z6PZaYM5qOUd Z8IuhXWM6p51 ZOMF3f7vJWHk ZQ2iKUJSFZp9 ZTc1NAa0ZrPC ZV52tZhp4sKZ
            ZVMtU7k5v3uL ZYe7wZAgzG8I ZdaRdVNObDkG ZhxiEOKMaNM3 ZjpPZ6mVwaTs ZzqfOR5NJipq aRJTpRFbcole aYj5jlmBC88V
            aZXuFr7KLuiZ aZtMZn2w7Ddu akVZYf2D1aA8 akw7NMbl7wpF ap1lVgoVlkI0 b4KZdYbKQCRI bCirdu8mD7zt bDGobtBHDHN1
            bYGMFag9qhrL bfwHHvVxuDuS bj392cp4hEsO bnFX2810n3I7 c2UWmB91zF9d c7GxNsrTPENJ cDG6oPDuWVlN cPcVCnQObWgF
            cWqYTn3rrO1J cWv7GrjOjF1P cp0gHakp5ShM cu0hA5Yoda76 cyVzfGPoQNly dA2IVBAxUKfd dB615uT7FHVr dJfxE1PrBVni
            dRxAa8k5jHf3 dTZLqCakuJhi dXtGlKqK5HfX dad19o2ANwru dfGimwdomTDb dpNcfeWIUkQA dtGJSFgieCC0 eAOlQIna0O63
            eNwLQrZjf75q eVhQjo1wUS8V eYPUGrKF7NxR eaCaGuXjVA4c eiIUvX6lOqtM esWRXRcOHxdU fLzoxeZQ8OLF fVrKwNnFDNYr
            fXFZa8GKIwWc fY5xWscjkJI1 faZixVqhSWU8 fjxdozqGpXo4 gPcgnebx4Pqz gPdOh7nw3ucW gbnFrynm9udO giWtkDKZA5mU
            goL7TznqXTdD h9YwXJycLThm hCb9ghr0Ru1z hEO0KyZ8WKyg hNtvB800Lfxi hQ4SgZjItk21 hU44VR9jW9KF heP6R1LT7pJn
            hpvdjaNSqKDz hrerUoymNfaw i4Rp0B6fQAIb i6Mc9QPJBPbG ibZeLTGZoXnP id2duUrOhBf1 ilka5iaDj2Yu inwfggxXAbOR
            j12d52x61ovi j1bntiacdNSy j72ARXlJKw3Z jRaALUDqe3UT jT7Umvwz8XDZ jiZhhLPq2PRr jrBBYdZf9gww jzMnXiho9hK4
            k81xMdgqxs7i k93mIvYOSN9V kCLVuCpcvtLe kGDrR5wwqIEv kI9D3Pk0KrSw kNnk5iaRV3D2 kVIbcatebSPP kiO44D412YSX
            kqy2RGIok4oi l4NhpWmFzi70 l7yatxGf3pBT lIQmdQez9NUV lJSLV0sV8XZl lUdVNAxzqrxV la2GLWkDlfYf m4ZiNOeIxofF
            m6SHcyHNhKQF m6bhGb7pFQRm mCTAZDNgwbcv mGOdJADF0YWc mMQnoeRruxst mP9rMI93M2jJ mY4XDzYByf2s mqyldexDOsyi
            mx4amnjeyvk6 mxtuSHFc8NZi nLWbdlqW3Bgh nUGkQ499f7SW npKBeLR0E5nl o7SfpyNobtKR oFBzV4OA0PFQ oHuPzU9wkFpy
            oufD58vMrmJo pBvgQBN3fckW pOMV7Lwkrlrn pRQ7OYtCjkWc pVav1XTcQDOG pZmmVG0OuJM6 pby2lFxBsR63 pcgBN0JhIVVW
            q112lohjekiX qFnGtSAvjleU qKHZE5IeaaT2 qLDZ55Tq3pyt qLZenrSEvtim qPzmrkzo7L4x qWFhkRjzEnZH qcCsACXZIICZ
            qmRaJvdpGnua qyFA2ZmOibla r7yDeaGmZCDh rOPjWW41mrW7 rQscahN1TUMP rXxFQFKTU70o raOrJGLfUHUZ s3CebPV2EVIO
            s8aLpdfdvaPF sCmcpZQLz2NJ sG6bUsuLN1UA sGs1OES9RURb sJwzyw3nXWzg sc1vff3P7HB0 t2ubFtukzeuL tL7GcFtW0Ong
            tQX6PpyRlSpF tnkrebr2frC3 u1ZmIJV7wGdW u2BfXQyewrLa uNAqnuI9ULOv uX7ru3dbOwdv uZyTMXYifNwG um9FPqmtgoKA
            umr94rtU373Z uv1hsyva2It7 uxhIR7yaSlEn v4e3HivsHnlz v6rHw3fMhKrR vL6u2Nwqhjfe vMOCFf9b04uc vjRR6VtUmBFG
            vuJ7bPqru27G wEKHNOUybyhR wFxs4YgY1pcn wJi9oQRcacUD wNzOYflbTbWd wZYAqVGc5t8f wdG0oyxnOOH0 wdqL4d68FUB7
            wj9eJLfa6XJo wjR9vLBFYPBM ww4uvpGTGJB9 wzRBpROtBjBK x2CXPY9Bdeck xJ0eyyJK48GS xRCvOqCRPhvd xSaXxx3zEcwL
            xVYRslHL9hhq xX1uKZcxJGag xn5Fwjae8She y64Eem1KoBxZ yARONdvuFynR yGBYfIeagT34 yHIvLlP387PD yLGT0A21Mbbe
            ySg1HJJkOU2X yZe2mjWgIgxi yZoYFEnk5qH5 ycd9KiqDqwob yppyBURpwg0W yuHZaBu9zg08 yy9mkkNZrDhP z0bHCpuSx7jb
            z5JwI2CplCiU zITyE0Q9gVWK zRflSFESpQqT zX4KeMZnq93w zmtUVnEaEc03 znZCutFYvEGC zvkiCXufLs6Y zz8caon2GWbT
            """.split()
        ),
    ),
    ("ChatterboxSingleSpeakerInference", "storage", "wav"): (
        "one <i>.wav per question costs an inode per question on the inode-bound /hpcwork volume; a new question "
        "set writes the same samples as one arrow clip store (storage='hf_pcm16', the default; clip_store.open_clips)",
        frozenset({"2DS1UdG3PQF6", "GEU7kvtQNfHR", "WAtkZCld6dEX", "elB799s4bd5Z", "nEEETFPmeu7Y", "zHKb1kYisIvC"}),
    ),
    ("SeamlessAudioDownloadJob", "list_empty_audio", True): (
        "a recording with no samples was written as a 0-byte FLAC and its interaction listed in manifest.jsonl (the "
        "separation benchmark then failed on it); a new download skips it (list_empty_audio=False, the default)",
        frozenset({"6JZrqGiswAtK", "krqyMRk3a6FR", "oi0cFctpuCc3", "wMDS9zd0Dr3a"}),
    ),
    ("MergeSeamlessAudio", "layout", "symlinks"): (
        "one symlink per shard file costs an inode per file on the inode-bound /hpcwork volume; a new merge writes "
        "only manifest.jsonl pointing into the shards (layout='manifest', the default; transcript_util."
        "seamless_interactions reads both)",
        frozenset({"IAaGYhG0yLjO"}),
    ),
    ("SftWriteDialogues", "writer_version", 16): (
        "the writer of 2026-12-07 and before: a custom assistant's name and operator are invented by the writer, the "
        "identity cap counts them as dialogues finish (which dialogues are kept depends on thread order and worker "
        "count), a review rewrite can rename past the cap, a repeated user fact counts twice, a user_facts language "
        "tie follows PYTHONHASHSEED; a new job writes at sft_dialogues.WRITER_VERSION (the default)",
        frozenset(
            {
                "0BS432CAdeCL",
                "0KtkFrpmVkZT",
                "0Qo7HwY4ZS7L",
                "0RGi2dTLTzBV",
                "0YIUAgJYCRF0",
                "0nCiBBiRnryR",
                "18DBu0jl9ZT1",
                "1FpH6NFeOOpq",
                "1JH1IroNfAqj",
                "1UVyUbU3kyDd",
                "1YfKUuUpBE4h",
                "1ZFITvJj8o38",
                "1daEmkYImmeZ",
                "1eTOd8NH7efq",
                "1jXZb12KL9Fq",
                "1qLk0em4ltpT",
                "1rE6GgISuxrh",
                "1wQBSywIYmH5",
                "21h6XrHL3msQ",
                "2RVucF5NRHt6",
                "2fn68m5TMQFv",
                "2vV6zv7MTpMz",
                "2zuu9BuVBu2m",
                "30a4iJ8jPgd2",
                "316Xv0smyvrI",
                "3A51HuSeCcX4",
                "3FODAn9rMlSo",
                "3HcWbKuAUvvw",
                "3MB7jaVOFwYD",
                "3RIimoRxwW0q",
                "3WTUO6By1O9J",
                "3dTOcCaqJyvi",
                "3gKtlfGCmNxc",
                "3kfFdQq6fClh",
                "3sJ51CELSouG",
                "48Xp2DnkjKSH",
                "4BqMWm9Qsw83",
                "4YuQU1jAmNKt",
                "4hWzxpfLhpRR",
                "4mBsTgQSozrx",
                "4vkTtVVxnKR6",
                "5JpUMzKYcN3f",
                "5UtVvADH5Nt4",
                "5ennmezJbwEw",
                "5jHgANFu35yT",
                "5mDhJ5AR55BE",
                "5pDn03QzuqR3",
                "5qNPI4Ift0nA",
                "5sz3QAKwm2Ez",
                "66LuXGyzLxKA",
                "6DVrkjpBWAvZ",
                "6ERox0CMkKK6",
                "6WHMKrtWlSee",
                "77Z2Xza7AYmQ",
                "7AZYYACmGNyk",
                "7BiNqnBwpMVK",
                "7DFaTodMEJaW",
                "7Fzn8ZiRxMK0",
                "7GDWRBNnFYiC",
                "7McHXGHSiOHE",
                "7WLQSXZ8pIDf",
                "7YnJQIi2oNz5",
                "7ZNZDfZDWVn6",
                "7eZWTw0oAilR",
                "7f7Yt6i2bpSo",
                "7lOki1Ok7Axn",
                "7vQaHnXHS5fW",
                "7wfaMWHWKDba",
                "85Ud1hKkMtra",
                "8IoClEsDbu5R",
                "8NnjbW5MITli",
                "8P8SCyjO61jS",
                "8QWvyBXEaoJu",
                "8TZQTiDcQGAY",
                "8fY5JdMkMVqZ",
                "8gF9V2mR3t5Y",
                "8gb9FUK4k7ID",
                "8ohrXJPuMhwo",
                "90PYBHNb7tnE",
                "90WzVFgpswQz",
                "9hemY95K7xJn",
                "A7jjIhnEpRl9",
                "AEboQm49HBAb",
                "ATtnU6SNa8Qk",
                "AdIUgSFs91h9",
                "Ag6mFDpMLBuD",
                "AllqqypUdXys",
                "B5OkWDmowCB0",
                "B8gURMJxX8XV",
                "BEVyAMGxsq65",
                "BKNmbVg3MlwX",
                "BVVxcAxF8mR7",
                "BYy80BXNhQ3I",
                "Bh67y5crqbEf",
                "C2xCZkN4boWQ",
                "C9220TQUZzEK",
                "C9PsOH2Kheps",
                "CFtHElN6muRC",
                "CWOLV0LJTn8O",
                "CeLcyZ3MAVGD",
                "CgEtuvHPvPig",
                "CpIO00EBq9xH",
                "CqjyID226hlV",
                "CuaOOvWDQ2sQ",
                "D44BcEWZkxmS",
                "DLDUHXFtWgDc",
                "DPHRX9cxrVvJ",
                "DeeMucquvteH",
                "DmUgvCzR1ZMy",
                "Dp76Ggc140Va",
                "EPYrjj3nYmfP",
                "ERVNq20py2Tq",
                "ESs1hpjMtptb",
                "EWClhLc3ltHW",
                "EY9xz1DQiJoB",
                "EnzC3Uzmwbgp",
                "F6SbnCcAOKsh",
                "FOMvhBth41mo",
                "FPtko0GFEBOx",
                "FUbNPSRYxjNY",
                "FWDfdJGk5dR5",
                "FXMfw077z07W",
                "FmYOIA9wzVGY",
                "FzoEqL4Uypj6",
                "GCrN3ByKu027",
                "GUJw4sbSgc06",
                "GaUcgjNURd8Q",
                "GdNyRxckFslW",
                "GmyyeIVNCQXh",
                "H490OuGv4rGW",
                "HOnn671N45qk",
                "HZ2ZMbvjMMpm",
                "HiJBjeyUn1Lw",
                "HiaJiQpGwG3l",
                "Hmsciztj46Dn",
                "Hqo0xP31fXpG",
                "I17t736vSNf9",
                "IAqmm1TSaWdf",
                "IF869jpdLNkF",
                "IFhcwLWTuru8",
                "IJgaLLV4ewwk",
                "IYc9BiOm6lj6",
                "IluW3tWPfgf0",
                "ImjxclMfRSsm",
                "IqpyMYfSlQt5",
                "IsDBHScBcgZD",
                "J9G4mND1rIBp",
                "JAGKgVFYNWnB",
                "JGlinbv8IdDb",
                "JSqQ4Al3fAI4",
                "K99hsJrIFlLv",
                "KC6oRb1ixW2X",
                "KNBAHVIW0BC6",
                "KNjttdjXsC03",
                "KtAaN3x3kVR5",
                "KtP39epRdZkx",
                "KwPBuQOvnCUG",
                "L1jQrmDue58X",
                "L4M2i5YkvP84",
                "LZUK8zJyUJz1",
                "LacUGIADVuOg",
                "LlzV80TCuqGQ",
                "MAM806A8IzG5",
                "MCsm4vrLuXrA",
                "MJvlP4Puc62h",
                "Mhm4R7oJqhAS",
                "N6UWDJmBLPjf",
                "NP5Sv2xXdxQ7",
                "Na05KQaYsdq2",
                "NgXbkDpbbsZK",
                "NjH8N7Asuxuq",
                "NoS7FdUflHF7",
                "NtG4tnjLNMVa",
                "NzN140nxg2aN",
                "NzNG3mM79Blu",
                "OD71nHdch1tS",
                "OHWSxzSvYjGg",
                "OSiY4Pw524TQ",
                "OTFCQN1Nrz1n",
                "ObrnXPSwy7SM",
                "OcTBJr9maXMg",
                "OiLEqflBC9HC",
                "OjG4p0sY0vFp",
                "PMtwTPFEMVIa",
                "PRx52fNZY5uv",
                "PYd0mzsYHxEX",
                "PiQ0cD4CkY9p",
                "PjIhUisNyyjZ",
                "Px04qwC1d2jz",
                "QEeQG3Jk4kyc",
                "QG2G6kJIHR3u",
                "QIyTJsYxuTLN",
                "QQConrXI93jR",
                "Qh81YpoWqBQV",
                "QqPzx6qgAAp1",
                "QwvbqJNNdNkp",
                "QyBCRPXqPiBB",
                "R3zth7ZWr8Wl",
                "RrGJF7SKPYek",
                "RroGImrC2Nru",
                "RyMnO3XiCye3",
                "S19gmI29n3Sc",
                "SAT0JPS1rJmv",
                "SDLcOrph4OjJ",
                "SSZcVYsuHPLD",
                "SWcWjIzaHmb3",
                "SZtxeNksdFZE",
                "SdEVIgplePjm",
                "SkmC8vCUyOXT",
                "So0Ox0KhuLnl",
                "TCW6svnd48At",
                "THzxC2E75rZ1",
                "TK4TrS2qI8zY",
                "TQsmnfVUKQjb",
                "TSV16Vrt240e",
                "Ti3a1JBt2MK5",
                "Tt8jYtd6XWky",
                "U3jez0u7PdZ1",
                "U4uKcrirhpfe",
                "UKhc4IBW1MRm",
                "URZVcB5D4eYG",
                "V3JL8v2nBdeN",
                "VFMU9sVKhzPX",
                "VI0lJIZqLByj",
                "VWNEmCyrui3x",
                "VWfE9korl4MO",
                "VaQINjbfZ6vh",
                "VbIewh5n7rdF",
                "VepVSbaiDj9L",
                "Vr8hecttA3NX",
                "VuQvVgiUD6FY",
                "W0FByAQmxTNp",
                "WAdp7CZXliRB",
                "WJpHOprcFhZ6",
                "WeBW3PTzf9M2",
                "WhtMmGYmzEM7",
                "WnqafHpNXkWS",
                "WvxwGRbWTFsg",
                "Ww3R8Y07YfXK",
                "X57kXpJiiibP",
                "X7Fl7vgzV0GK",
                "X8dlsy73IIul",
                "XDWOc5m7napc",
                "XG8qA47K3WmZ",
                "XLK1oNBwZNDZ",
                "XUWBElB0FjAH",
                "XeK8Y6Off7AD",
                "XlHlAMx7wsOO",
                "XrcLj3BxVFwL",
                "XzCQe8eFc4tf",
                "YKVJAAcjeC0G",
                "YL0KBq0eUrA2",
                "YOkp0NzdBA3f",
                "YWolgkRtOHL2",
                "YbAjIfUajqLp",
                "Ye6A1uAdqiek",
                "YfEYme6XGyrf",
                "YgwYAmwfJ1Gj",
                "YkTyZDdMZJNr",
                "Z9AOLCW0fUt1",
                "ZJCUwIeeBbVI",
                "ZO2UPwr7fp8d",
                "ZT03PCpa28vj",
                "Zbu2tW8XDLS3",
                "ZbxbDlOOfnxU",
                "ZplqgGMnMsGc",
                "ZuuD1UTqdZRe",
                "a2P4RkldlssA",
                "a4GqYBEUKaWQ",
                "aA6zXwhfsRGI",
                "ajkByxxiusVU",
                "aqlLpg67RsHZ",
                "arKmsqrECC1E",
                "avXWka7IlMk9",
                "bASslwTOBCJ8",
                "bHMb36NZ9rR7",
                "bbR5QCMKu5tu",
                "bfygg4XoEAd5",
                "bjstFGh1zWpH",
                "bsaBb5GzUMg2",
                "cBHq9FccpmGI",
                "cD087RpFiK19",
                "cNkXTUHlf6kS",
                "cNnOgS7W8IHj",
                "cOa8vDBnurcu",
                "ci07e0A38UxO",
                "co0pxLQ81Dhu",
                "cvcMgrSybGTG",
                "cwZvLtSMt70a",
                "cxsEjWVBDqKX",
                "dE4ljLzWFWKZ",
                "dM2tZc3b9uY8",
                "dPIoYltJyPOj",
                "dcJfPjm8ChCT",
                "douODRHhlvRl",
                "e4edLtB6gY3x",
                "eHtx10q9LWak",
                "ePLRhSzo5eGM",
                "eQJksYyBZXtg",
                "elPv9BePsPbw",
                "emj0zyQe1Eno",
                "eyGeAJUsnRxf",
                "fCTrnRdZ7SNU",
                "fJ4Fm5F9O43c",
                "fJh2ZRQcfcjT",
                "fLm2j180pXlZ",
                "fSwLVljvf3aX",
                "ftFBseULuWC3",
                "g5HHaZms4FNk",
                "gDFIZkE5gQbk",
                "gIXeGATCUtzj",
                "gNvkNU8fjNrH",
                "gUqeqn2EShsA",
                "gYUSrfoudJbX",
                "gmVTTDdF0Gnr",
                "gtWhNTPRZva6",
                "gyGjrXYkIjjL",
                "h2jm10XIpyJV",
                "hZH2dvoqTtXo",
                "haItJ6XBvfGW",
                "haRg4zEImVlU",
                "hetfg30YgeHE",
                "hfa9N06AEUb9",
                "hsSuhXH18iqv",
                "hvF5fNu76z7U",
                "i0dDgNR2MYmb",
                "i8iBBkKYdcWz",
                "iHFiPnfz4xan",
                "iIFKDRyeIKny",
                "iKooioDPG3f5",
                "iP3jRteq7DTI",
                "iUAPBOXkOhRi",
                "iUSmHROnO4BV",
                "jGaqaXZ9r4OZ",
                "jNVEfE2PHw0r",
                "jWxTFdJ4Vuer",
                "jY2ks1gztMCa",
                "jattSTQxxVTA",
                "jeLnyYhXsRVQ",
                "jokk09WiEpFI",
                "k6Zli8lbqttn",
                "kXyyHnbd202h",
                "kZWvPsLiGel6",
                "kk0uCBqFqzJu",
                "kuUce71rCvkF",
                "l5mWujevK4lF",
                "lK9PPswgegtY",
                "lRx2cRUBJln6",
                "lXQ0Rfl2EBJP",
                "lew3kFkjXEDK",
                "lq3XwK96pVen",
                "mEWTnFR3CgyU",
                "mHVOi5ymo93H",
                "mMXWvtW8HUKj",
                "mZ9Zlffy5WIy",
                "mb8pm3cftlIs",
                "mhU6WrsYrJye",
                "mrDYBJ0hywG2",
                "nAsFLrBYPUJD",
                "nJhfwkaOaiOv",
                "nJktAFYxOsF5",
                "nNVLFrqv54Vw",
                "nQUZzASj4j8k",
                "nudHuRUGYT0P",
                "o3K4MKQrYJYw",
                "o3XVx2bCwajh",
                "oJSRCU35mtFU",
                "oLCttifIdwfN",
                "oSNDgOaXt1yc",
                "oVgwMPKHaMyb",
                "omOHIPPHEron",
                "otsjRC77m3wm",
                "pF0HtZcphQy3",
                "pGuXcTfUmQxj",
                "pfgC6MVu5FTO",
                "pn51AMiD0nrn",
                "qWU6m0gTT2o2",
                "qeLfzh7TwHM8",
                "qgxC5iGLeSIe",
                "qhJXVPMTQpDk",
                "qkVVM1TEGQFW",
                "qtz2Grx5RjCJ",
                "qxbpJfXdBhiH",
                "rDCjmbT3bHUr",
                "rKCNrNK2ISvU",
                "rT0MlubnPeVl",
                "rXcrxUqiuEtf",
                "riEkvh2tqQNr",
                "rsoWF1QSrkYu",
                "rtmW7QUtRMrC",
                "saz8eZ6MoZ6i",
                "sjuuFDCLPVfg",
                "sr98aZUy3Z90",
                "t16wDIfykmNV",
                "t1Csz8C78XdZ",
                "tJWbBsjpu4fF",
                "tZ42itRhalpt",
                "thVWs5ulP5s5",
                "ti4jUVHWLhIB",
                "tsVZkH8rQBsB",
                "tvPhNUjnCMMA",
                "u4iwWihR5RAd",
                "u8J3WIcmrsa4",
                "uIVTHe8cvnwC",
                "uQBcqjL4D67E",
                "ug7JymqKn5y4",
                "uhjyoIUqA1w3",
                "uiMsouPJlL0X",
                "uiczOvt9YwaO",
                "uvnpeYicZsCn",
                "v1KvNjwJINCj",
                "v1fCfVfnwiqc",
                "v7X0c3MPfPM2",
                "vf0PniGT9ZFM",
                "vif0Cxnwp18S",
                "vlqNayrdnqHt",
                "w9i3oeBe3vlZ",
                "wOOamh49dj5A",
                "wcwbc6v0kwuH",
                "wz0JaODjVCVf",
                "x9fP11pk7TwK",
                "xF9Y7HM48Ul8",
                "xbnxwo6c1Ss8",
                "xolB1FjSrG3K",
                "yPgnZm8MCUCz",
                "yZ1tCgeyERwN",
                "yuyGwWA0XTJy",
                "yvFX4hbRYg3T",
                "z0ipg4YDEf2C",
                "zeE9CpVNS7yo",
                "zmj1CmQlbvZV",
                "zvpgXXa5mFYZ",
            }
        ),
    ),
}
#: every slicing built before 2026-12-23 splits dialogues at DuplexChat's gap to the previous segment in START order
#: (not at real silence); the clamp pin's jobs are all of them (the graph held no other slicing then)
LEGACY_PINS[("PodcastDialogueSlice", "true_gap", False)] = (
    "DuplexChat's split measures the gap to the previous segment in start order, so 59.8% of rows start while "
    "someone is still talking; a new slicing splits at >= gap_seconds of real silence (the default)",
    LEGACY_PINS[("PodcastDialogueSlice", "clamp_row_start", False)][1],
)

#: Pins that concern only some jobs of a class (the value is right elsewhere): (class, attribute, value) -> predicate.
APPLIES = {
    ("MTRDuplexEval", "redetect_pause", False): lambda j: j.dimension == "conv_features" and j.scenario == "pause",
    ("MTRDuplexInference", "engine_version", 1): lambda j: j.mtr_backend in MTR_FIXED_ENGINE_BACKENDS,
    ("PersonaSelfPlay", "partner_aligned", False): lambda j: getattr(j, "family", "personaplex") == "personaplex",
}

#: MTR driver backends whose engine was fixed after their first cells ran (engine_version 2 = the fixed engine).
MTR_FIXED_ENGINE_BACKENDS = ("personaplex", "moshirag")


def pinned_or_default(job_cls, attr: str, legacy_value, new_value=None, legacy_only=None, **kwargs):
    """``job_cls(**kwargs, attr=legacy_value)`` if that is one of the pinned jobs (a job built before the fix, same
    hash), else ``job_cls(**kwargs)`` with the default (the fixed behaviour). The one way a call site that once pinned
    the legacy value builds its job, so a NEW job from the same code never inherits it. ``new_value``: the value a new
    job gets when the class default is still the legacy one (None = the class default). ``legacy_only``: further legacy
    values the pinned jobs carry, set on the legacy build only (the pin's ids are those jobs')."""
    legacy = job_cls(**kwargs, **{attr: legacy_value}, **(legacy_only or {}))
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
