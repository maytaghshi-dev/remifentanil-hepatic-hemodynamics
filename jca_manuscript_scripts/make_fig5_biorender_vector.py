#!/usr/bin/env python3
"""Generate publication-grade serious BioRender-style Figure 5 (pure programmatic SVG ->
Chromium headless vector PDF -> 600 dpi PNG + EPS, ZERO AI-generated raster elements).

Design follows the clean flat 4-column serious medical aesthetic:
  - Col 1: Authentic anterior human liver with multi-branch RHA tree, portal vein, gallbladder,
           Nathanson retractor compressing LHA (S = 50%), and subtle dusky violaceous distal left lobe
  - Col 2: OPRM1 label strictly ON TOP of translucent red X (zero text occlusion), clean arterial wall
           cross-section (endothelium + VSMC media, 25/25 eligible donors+), CaV1.2 & alpha1A cards (NE abbreviated)
  - Col 3: Dual hemodynamic hit (Path A remifentanil alone r=0; Path B + NE rescue MAP 68.7 mmHg)
  - Col 4: Serious histological periportal hepatocytes (no cartoon faces) + unified n=1,506 & 7-day ICU data
"""
import os
import subprocess
from PIL import Image

OUT_DIR = "./figures"
SVG_PATH = os.path.join(OUT_DIR, "fig5_jca_mechanism.svg")
PDF_PATH = os.path.join(OUT_DIR, "fig5_jca_mechanism.pdf")
PNG_PATH = os.path.join(OUT_DIR, "fig5_jca_mechanism.png")
EPS_PATH = os.path.join(OUT_DIR, "fig5_jca_mechanism.eps")
HTML_TMP = "/tmp/fig5_jca_mechanism_render.html"

SVG_CONTENT = """<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">
  <defs>
    <style>
      .t-main  { font-family: 'Liberation Serif', 'DejaVu Serif', Georgia, serif; font-weight: 700; fill: #141923; }
      .t-h     { font-family: 'Liberation Serif', 'DejaVu Serif', Georgia, serif; font-weight: 700; fill: #141923; }
      .t-b     { font-family: 'Liberation Serif', 'DejaVu Serif', Georgia, serif; font-weight: 400; fill: #1F2937; }
      .t-bi    { font-family: 'Liberation Serif', 'DejaVu Serif', Georgia, serif; font-weight: 700; font-style: italic; fill: #141923; }
      .t-i     { font-family: 'Liberation Serif', 'DejaVu Serif', Georgia, serif; font-style: italic; fill: #1F2937; }
      .t-s     { font-family: 'Liberation Serif', 'DejaVu Serif', Georgia, serif; font-weight: 400; fill: #475569; }
      .t-lbl   { font-family: 'Liberation Serif', 'DejaVu Serif', Georgia, serif; font-weight: 700; fill: #1E293B; }
    </style>

    <linearGradient id="liverGrad" x1="0%" y1="45%" x2="100%" y2="35%">
      <stop offset="0%"   stop-color="#C86D52"/>
      <stop offset="52%"  stop-color="#BF624B"/>
      <stop offset="68%"  stop-color="#A86168"/>
      <stop offset="86%"  stop-color="#8B5A78"/>
      <stop offset="100%" stop-color="#764C6D"/>
    </linearGradient>

    <linearGradient id="steelGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%"   stop-color="#E2E8F0"/>
      <stop offset="55%"  stop-color="#CBD5E1"/>
      <stop offset="100%" stop-color="#94A3B8"/>
    </linearGradient>

    <linearGradient id="gbGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%"   stop-color="#6FA37A"/>
      <stop offset="100%" stop-color="#4A7A56"/>
    </linearGradient>

    <marker id="arrDark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1.2 L 8.5 5 L 0 8.8 z" fill="#1E3A5F"/>
    </marker>
    <marker id="arrSmall" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#334155"/>
    </marker>
    <marker id="arrGold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#C4621A"/>
    </marker>
  </defs>

  <!-- Pure clean white background -->
  <rect x="0" y="0" width="1600" height="900" fill="#FFFFFF"/>

  <!-- Main Header -->
  <text x="800" y="42" text-anchor="middle" class="t-main" font-size="25">
    Proposed Conditional Pathway: High-Dose Remifentanil and Left Hepatic Lobe Hypoperfusion
  </text>
  <line x1="26" y1="56" x2="1574" y2="56" stroke="#CBD5E1" stroke-width="1.5"/>

  <!-- 4 Clean Serious Editorial Columns -->
  <rect x="26"   y="72" width="356" height="752" rx="4" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1.3"/>
  <rect x="412"  y="72" width="368" height="752" rx="4" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1.3"/>
  <rect x="810"  y="72" width="388" height="752" rx="4" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1.3"/>
  <rect x="1228" y="72" width="346" height="752" rx="4" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1.3"/>

  <!-- Inter-column solid navy progression arrows -->
  <line x1="384"  y1="448" x2="408"  y2="448" stroke="#1E3A5F" stroke-width="3.2" marker-end="url(#arrDark)"/>
  <line x1="782"  y1="448" x2="806"  y2="448" stroke="#1E3A5F" stroke-width="3.2" marker-end="url(#arrDark)"/>
  <line x1="1200" y1="448" x2="1224" y2="448" stroke="#1E3A5F" stroke-width="3.2" marker-end="url(#arrDark)"/>

  <!-- ====================================================================== -->
  <!-- COLUMN 1: SURGICAL RETRACTION + STEATOTIC LIVER -->
  <!-- ====================================================================== -->
  <rect x="40" y="86" width="24" height="24" rx="3" fill="#1E3A5F"/>
  <text x="52" y="103" text-anchor="middle" font-family="Liberation Serif" font-weight="700" font-size="15" fill="#FFFFFF">1</text>
  <text x="214" y="102" text-anchor="middle" class="t-h" font-size="17.5">Surgical Retraction</text>
  <text x="214" y="124" text-anchor="middle" class="t-h" font-size="17.5">+ Steatotic Liver</text>

  <text x="166" y="160" text-anchor="middle" class="t-b" font-size="13.5">Laparoscopic liver</text>
  <text x="166" y="177" text-anchor="middle" class="t-b" font-size="13.5">retractor blade</text>
  <line x1="258" y1="200" x2="258" y2="232" stroke="#1E293B" stroke-width="2.2" marker-end="url(#arrSmall)"/>
  <line x1="286" y1="200" x2="286" y2="232" stroke="#1E293B" stroke-width="2.2" marker-end="url(#arrSmall)"/>

  <!-- Anterior Human Liver -->
  <path d="M 188,244
           C 122,232 58,272 48,342
           C 42,386 58,426 80,432
           C 110,436 146,396 188,374
           C 226,356 266,348 312,334
           C 346,324 366,306 364,292
           C 360,276 318,260 256,250
           C 230,246 208,246 188,244 Z"
        fill="url(#liverGrad)" stroke="#6B3328" stroke-width="1.8"/>

  <!-- Subtle ischemic violaceous congestion tint over distal left lateral lobe -->
  <path d="M 244,251
           C 298,259 356,276 362,292
           C 364,306 344,322 310,332
           C 278,342 252,347 238,351
           C 234,318 236,282 244,251 Z"
        fill="#6D3B72" opacity="0.28"/>

  <!-- Falciform ligament -->
  <path d="M 206,247 C 204,290 202,332 198,369" fill="none" stroke="#EFE6E1" stroke-width="3.2" opacity="0.78"/>
  <path d="M 206,247 C 204,290 202,332 198,369" fill="none" stroke="#7A4E48" stroke-width="0.9" opacity="0.65"/>

  <!-- Steatosis lipid droplets -->
  <g fill="#E9B84A" stroke="#A6761B" stroke-width="0.75" opacity="0.86">
    <circle cx="88"  cy="314" r="5.5"/>
    <circle cx="116" cy="286" r="6.2"/>
    <circle cx="152" cy="274" r="5.0"/>
    <circle cx="76"  cy="362" r="5.2"/>
    <circle cx="136" cy="346" r="5.8"/>
    <circle cx="174" cy="306" r="4.8"/>
    <circle cx="104" cy="396" r="4.6"/>
    <circle cx="228" cy="284" r="4.8"/>
    <circle cx="288" cy="296" r="5.0"/>
    <circle cx="328" cy="298" r="4.2"/>
  </g>

  <!-- Emerald Gallbladder -->
  <path d="M 142,390 C 128,402 120,424 130,434 C 140,444 162,434 166,416 C 169,402 162,386 152,385 Z"
        fill="url(#gbGrad)" stroke="#335C3E" stroke-width="1.3"/>

  <!-- Portal Vein -->
  <path d="M 206,472 L 204,370" fill="none" stroke="#2B6CB0" stroke-width="7.2" stroke-linecap="round"/>
  <path d="M 204,370 C 180,352 152,338 128,332" fill="none" stroke="#2B6CB0" stroke-width="3.4" stroke-linecap="round" opacity="0.78"/>
  <path d="M 204,370 C 224,352 246,336 272,326" fill="none" stroke="#2B6CB0" stroke-width="2.6" stroke-linecap="round" opacity="0.72"/>

  <!-- PHA -> MULTI-BRANCHING RHA TREE (S5-S8) & PINCHED DISTAL-PURPLE LHA (S2-S4) -->
  <path d="M 184,472 C 184,436 186,404 191,368" fill="none" stroke="#B8292F" stroke-width="6.0" stroke-linecap="round"/>
  <path d="M 191,368 C 170,358 148,348 128,334" fill="none" stroke="#B8292F" stroke-width="4.4" stroke-linecap="round"/>
  <!-- RHA Anterior S8 & S5 twigs -->
  <path d="M 146,346 C 138,320 142,294 156,272" fill="none" stroke="#B8292F" stroke-width="3.0" stroke-linecap="round"/>
  <path d="M 142,308 C 126,294 114,282 104,274" fill="none" stroke="#B8292F" stroke-width="2.2" stroke-linecap="round"/>
  <path d="M 148,292 C 162,282 174,270 182,262" fill="none" stroke="#B8292F" stroke-width="1.9" stroke-linecap="round"/>
  <path d="M 146,346 C 134,364 124,380 116,396" fill="none" stroke="#B8292F" stroke-width="2.7" stroke-linecap="round"/>
  <path d="M 132,368 C 144,376 154,382 162,386" fill="none" stroke="#B8292F" stroke-width="1.8" stroke-linecap="round"/>
  <!-- RHA Posterior S7 & S6 twigs -->
  <path d="M 128,334 C 106,330 88,318 72,300" fill="none" stroke="#B8292F" stroke-width="2.9" stroke-linecap="round"/>
  <path d="M 96,322 C 86,304 82,288 84,276" fill="none" stroke="#B8292F" stroke-width="1.9" stroke-linecap="round"/>
  <path d="M 128,334 C 106,346 86,362 72,384" fill="none" stroke="#B8292F" stroke-width="2.8" stroke-linecap="round"/>
  <path d="M 96,356 C 82,360 70,362 60,360" fill="none" stroke="#B8292F" stroke-width="1.8" stroke-linecap="round"/>
  <path d="M 86,368 C 88,384 92,398 96,408" fill="none" stroke="#B8292F" stroke-width="1.7" stroke-linecap="round"/>

  <!-- LHA trunk -> S4 -> pinched throat -> distal dusky purple S2/S3 -->
  <path d="M 191,368 C 212,350 232,334 252,320" fill="none" stroke="#B8292F" stroke-width="3.6" stroke-linecap="round"/>
  <path d="M 218,346 C 216,322 214,300 218,280" fill="none" stroke="#A62B3A" stroke-width="2.0" stroke-linecap="round"/>
  <path d="M 252,320 C 266,310 280,304 294,300" fill="none" stroke="#7A2454" stroke-width="1.8" stroke-linecap="round"/>
  <path d="M 294,300 C 314,292 332,288 348,292" fill="none" stroke="#5B2C6F" stroke-width="2.2" stroke-linecap="round"/>
  <path d="M 318,291 C 328,282 338,278 346,278" fill="none" stroke="#5B2C6F" stroke-width="1.5" stroke-linecap="round"/>
  <path d="M 294,300 C 314,304 332,308 348,304" fill="none" stroke="#5B2C6F" stroke-width="2.1" stroke-linecap="round"/>
  <path d="M 316,304 C 324,312 330,318 336,320" fill="none" stroke="#5B2C6F" stroke-width="1.4" stroke-linecap="round"/>
  <ellipse cx="272" cy="310" rx="14" ry="8" transform="rotate(-22 272 310)" fill="none" stroke="#D99B26" stroke-width="2.0"/>

  <!-- Nathanson Retractor Blade -->
  <path d="M 332,162 L 348,168 L 308,266 L 236,268 L 234,252 L 296,250 Z"
        fill="url(#steelGrad)" stroke="#475569" stroke-width="1.6" stroke-linejoin="round"/>

  <!-- Labels -->
  <text x="86"  y="244" text-anchor="middle" class="t-lbl" font-size="14" fill="#991B1B">RHA (S5–S8)</text>
  <text x="172" y="458" text-anchor="end"    class="t-lbl" font-size="14" fill="#991B1B">PHA</text>
  <text x="218" y="454" text-anchor="start"  class="t-b"   font-size="13" fill="#1E4E8C">Portal vein</text>
  <text x="218" y="470" text-anchor="start"  class="t-s"   font-size="12" fill="#1E4E8C">(CO₂-reduced)</text>
  <text x="312" y="366" text-anchor="middle" class="t-lbl" font-size="13.5" fill="#5B2C6F">LHA pinched</text>
  <text x="312" y="382" text-anchor="middle" class="t-s"   font-size="12"   fill="#5B2C6F">(S = 50%, distal purple)</text>
  <line x1="296" y1="352" x2="279" y2="321" stroke="#5B2C6F" stroke-width="1.3" marker-end="url(#arrSmall)"/>

  <!-- Bottom Steatosis Omics Box (Col 1) -->
  <rect x="44" y="528" width="320" height="276" rx="4" fill="#F1F5FA" stroke="#B6C6DC" stroke-width="1.2"/>
  <text x="204" y="556" text-anchor="middle" class="t-h" font-size="15.5" fill="#1E3A5F">Steatosis (Human Liver Omics)</text>
  <line x1="64" y1="568" x2="344" y2="568" stroke="#CBD5E1" stroke-width="1"/>
  <text x="204" y="600" text-anchor="middle" class="t-b" font-size="14">
    Whole-liver <tspan font-style="italic">NOS3</tspan> / <tspan font-style="italic">KLF2</tspan> ↓
  </text>
  <text x="204" y="628" text-anchor="middle" class="t-b" font-size="14">
    NASH &amp; Hep <tspan font-style="italic">NT5E</tspan> ↓, Hep <tspan font-style="italic">ADA</tspan> ↑
  </text>
  <rect x="62" y="654" width="284" height="128" rx="3" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
  <text x="204" y="684" text-anchor="middle" class="t-h" font-size="14.5" fill="#1E3A5F">→ Blunted left-lobe vasodilatory</text>
  <text x="204" y="706" text-anchor="middle" class="t-h" font-size="14.5" fill="#1E3A5F">reserve (r → 0; modeled)</text>
  <text x="204" y="738" text-anchor="middle" class="t-s" font-size="13">
    CO₂ pneumoperitoneum reduces portal
  </text>
  <text x="204" y="758" text-anchor="middle" class="t-s" font-size="13">
    inflow; modeled HABR failure in compressed left lobe
  </text>

  <!-- ====================================================================== -->
  <!-- COLUMN 2: VASCULAR SMOOTH MUSCLE TARGETS (OPRM1 ON TOP OF RED X!) -->
  <!-- ====================================================================== -->
  <rect x="426" y="86" width="24" height="24" rx="3" fill="#1E3A5F"/>
  <text x="438" y="103" text-anchor="middle" font-family="Liberation Serif" font-weight="700" font-size="15" fill="#FFFFFF">2</text>
  <text x="606" y="102" text-anchor="middle" class="t-h" font-size="17.5">Vascular Smooth Muscle</text>
  <text x="606" y="124" text-anchor="middle" class="t-h" font-size="17.5">Targets (Human Atlases)</text>

  <!-- OPRM1 box: red X strictly UNDERNEATH, OPRM1 text strictly ON TOP! -->
  <rect x="436" y="146" width="320" height="66" rx="4" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <g stroke="#C62828" stroke-width="6.0" stroke-linecap="round" opacity="0.36">
    <line x1="566" y1="153" x2="626" y2="205"/>
    <line x1="626" y1="153" x2="566" y2="205"/>
  </g>
  <text x="596" y="175" text-anchor="middle" class="t-bi" font-size="16"
        stroke="#FFFFFF" stroke-width="4.5" paint-order="stroke" fill="#991B1B">
    OPRM1 Negligible (0.09% VSMC)
  </text>
  <text x="596" y="198" text-anchor="middle" class="t-s" font-size="13"
        stroke="#FFFFFF" stroke-width="4" paint-order="stroke">
    Visium spatial atlas: 0 / 4,333 spots (negligible arterial OPRM1 RNA)
  </text>

  <!-- Arterial Wall Cross-Section -->
  <circle cx="596" cy="340" r="108" fill="#FDF2F2" stroke="#334155" stroke-width="2.0"/>
  <path d="M 489,330 A 108,108 0 0,1 703,330 Z" fill="#FFFFFF" stroke="none"/>
  <text x="596" y="274" text-anchor="middle" class="t-s" font-size="12.5">Hepatic arterial lumen</text>
  <g fill="#F6C8CD" stroke="#9D4A56" stroke-width="1.1">
    <rect x="494" y="312" width="40" height="17" rx="4"/>
    <rect x="535" y="312" width="40" height="17" rx="4"/>
    <rect x="576" y="312" width="40" height="17" rx="4"/>
    <rect x="617" y="312" width="40" height="17" rx="4"/>
    <rect x="658" y="312" width="40" height="17" rx="4"/>
  </g>
  <g fill="#7A2E3A">
    <ellipse cx="514" cy="320.5" rx="6" ry="2.8"/>
    <ellipse cx="555" cy="320.5" rx="6" ry="2.8"/>
    <ellipse cx="596" cy="320.5" rx="6" ry="2.8"/>
    <ellipse cx="637" cy="320.5" rx="6" ry="2.8"/>
    <ellipse cx="678" cy="320.5" rx="6" ry="2.8"/>
  </g>
  <text x="596" y="304" text-anchor="middle" class="t-b" font-size="13">Endothelial layer</text>

  <g fill="#E4A2AA" stroke="#8A3C49" stroke-width="1.1">
    <ellipse cx="534" cy="348" rx="28" ry="9.5"/>
    <ellipse cx="596" cy="348" rx="30" ry="9.5"/>
    <ellipse cx="658" cy="348" rx="28" ry="9.5"/>
    <ellipse cx="564" cy="372" rx="28" ry="9.0"/>
    <ellipse cx="628" cy="372" rx="28" ry="9.0"/>
  </g>
  <g fill="#6B2735">
    <ellipse cx="534" cy="348" rx="8.5" ry="3.0"/>
    <ellipse cx="596" cy="348" rx="9"   ry="3.0"/>
    <ellipse cx="658" cy="348" rx="8.5" ry="3.0"/>
    <ellipse cx="564" cy="372" rx="8.5" ry="2.8"/>
    <ellipse cx="628" cy="372" rx="8.5" ry="2.8"/>
  </g>
  <text x="596" y="401" text-anchor="middle" class="t-h" font-size="13.5" fill="#6B2735">VSMC media</text>
  <text x="596" y="418" text-anchor="middle" class="t-s" font-size="11.0">(CACNA1C &amp; ADRA1A: 25/25 donors+)</text>

  <!-- CaV1.2 & alpha1A channels -->
  <g transform="translate(524, 424)">
    <rect x="-12" y="-14" width="10" height="30" rx="3" fill="#2B6091" stroke="#163859" stroke-width="1.2"/>
    <rect x="2"   y="-14" width="10" height="30" rx="3" fill="#2B6091" stroke="#163859" stroke-width="1.2"/>
  </g>
  <g transform="translate(668, 424)">
    <path d="M -12,-14 L 12,-14 L 12,16 L 5,16 L 5,0 L -5,0 L -5,16 L -12,16 Z"
          fill="#C97A2B" stroke="#7A4512" stroke-width="1.2"/>
  </g>
  <line x1="524" y1="444" x2="512" y2="486" stroke="#2B6091" stroke-width="1.8" stroke-dasharray="4,3"/>
  <line x1="668" y1="444" x2="680" y2="486" stroke="#C97A2B" stroke-width="1.8" stroke-dasharray="4,3"/>

  <!-- Left Card: CaV1.2 -->
  <rect x="428" y="490" width="162" height="314" rx="4" fill="#EEF4FA" stroke="#6E99C4" stroke-width="1.3"/>
  <rect x="428" y="490" width="162" height="46"  rx="4" fill="#2B6091"/>
  <text x="509" y="511" text-anchor="middle" font-family="Liberation Serif" font-weight="700" font-size="15.5" fill="#FFFFFF">CaV1.2</text>
  <text x="509" y="529" text-anchor="middle" font-family="Liberation Serif" font-style="italic" font-size="13.5" fill="#E2EDF7">(CACNA1C)</text>
  <text x="509" y="562" text-anchor="middle" class="t-h" font-size="14" fill="#1E3A5F">39.5% median VSMC</text>
  <text x="509" y="582" text-anchor="middle" class="t-s" font-size="12.5">Portal/Central: 27.8×</text>
  <line x1="444" y1="596" x2="574" y2="596" stroke="#B6C6DC" stroke-width="1"/>
  <text x="509" y="620" text-anchor="middle" class="t-b" font-size="13.2">Inhibited by remifentanil</text>
  <text x="509" y="641" text-anchor="middle" class="t-h" font-size="13.8" fill="#1E4E8C">4.95–14.69 nM free</text>
  <text x="509" y="661" text-anchor="middle" class="t-s" font-size="12.2">(Eleveld 2017 vs</text>
  <text x="509" y="678" text-anchor="middle" class="t-s" font-size="12.2">IC₅₀ = 38.9 nM)</text>
  <rect x="438" y="704" width="142" height="86" rx="3" fill="#FFFFFF" stroke="#9DB9D8" stroke-width="1"/>
  <text x="509" y="728" text-anchor="middle" class="t-h" font-size="13.2" fill="#1E3A5F">→ Systemic &amp; RHA</text>
  <text x="509" y="748" text-anchor="middle" class="t-h" font-size="13.2" fill="#1E3A5F">vasodilation;</text>
  <text x="509" y="772" text-anchor="middle" class="t-h" font-size="13.5" fill="#A62629">MAP drops</text>

  <!-- Right Card: Alpha-1A (strictly "NE" abbreviated!) -->
  <rect x="602" y="490" width="162" height="314" rx="4" fill="#FDF5EC" stroke="#D9A066" stroke-width="1.3"/>
  <rect x="602" y="490" width="162" height="46"  rx="4" fill="#B86420"/>
  <text x="683" y="511" text-anchor="middle" font-family="Liberation Serif" font-weight="700" font-size="15.5" fill="#FFFFFF">α₁A-Receptor</text>
  <text x="683" y="529" text-anchor="middle" font-family="Liberation Serif" font-style="italic" font-size="13.5" fill="#FDEBD7">(ADRA1A)</text>
  <text x="683" y="562" text-anchor="middle" class="t-h" font-size="14" fill="#7A3E0E">50.3% median VSMC</text>
  <text x="683" y="582" text-anchor="middle" class="t-s" font-size="12.5">(21.7% dual-positive)</text>
  <line x1="618" y1="596" x2="748" y2="596" stroke="#E6C39E" stroke-width="1"/>
  <text x="683" y="620" text-anchor="middle" class="t-b" font-size="13.2">Activated by NE</text>
  <text x="683" y="641" text-anchor="middle" class="t-s" font-size="12.2">(modeled; anchored to</text>
  <text x="683" y="660" text-anchor="middle" class="t-s" font-size="12.2">van Limmen 2022</text>
  <text x="683" y="678" text-anchor="middle" class="t-s" font-size="12.2">human hepatic flow)</text>
  <rect x="612" y="704" width="142" height="86" rx="3" fill="#FFFFFF" stroke="#E0B589" stroke-width="1"/>
  <text x="683" y="728" text-anchor="middle" class="t-h" font-size="13.2" fill="#8C3B10">→ Hepatic arterial</text>
  <text x="683" y="748" text-anchor="middle" class="t-h" font-size="13.2" fill="#8C3B10">vasoconstriction</text>
  <text x="683" y="772" text-anchor="middle" class="t-s" font-size="12.2">(bilateral clamp)</text>

  <!-- ====================================================================== -->
  <!-- COLUMN 3: DUAL HEMODYNAMIC HIT (3D-0D CFD) -->
  <!-- ====================================================================== -->
  <rect x="824" y="86" width="24" height="24" rx="3" fill="#1E3A5F"/>
  <text x="836" y="103" text-anchor="middle" font-family="Liberation Serif" font-weight="700" font-size="15" fill="#FFFFFF">3</text>
  <text x="1012" y="102" text-anchor="middle" class="t-h" font-size="17.5">Dual Hemodynamic Hit</text>
  <text x="1012" y="124" text-anchor="middle" class="t-h" font-size="17.5">(3D–0D CFD)</text>

  <!-- Path A -->
  <rect x="828" y="148" width="352" height="310" rx="4" fill="#EEF4FA" stroke="#6E99C4" stroke-width="1.3"/>
  <rect x="828" y="148" width="352" height="36"  rx="4" fill="#1E3A5F"/>
  <text x="1004" y="171" text-anchor="middle" font-family="Liberation Serif" font-weight="700" font-size="15" fill="#FFFFFF">
    Path A: Remifentanil Alone (r = 0)
  </text>
  <text x="1004" y="208" text-anchor="middle" class="t-b" font-size="13.8">
    Parallel steal into dilated systemic &amp; RHA
  </text>
  <text x="1004" y="228" text-anchor="middle" class="t-b" font-size="13.8">
    when compressed left lobe cannot dilate
  </text>
  <rect x="844" y="244" width="320" height="198" rx="3" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
  <path d="M 854,334 L 902,334" fill="none" stroke="#B8292F" stroke-width="7" stroke-linecap="round"/>
  <path d="M 902,334 C 932,320 962,302 996,286" fill="none" stroke="#D97324" stroke-width="10.5" stroke-linecap="round"/>
  <line x1="918" y1="326" x2="976" y2="296" stroke="#FFFFFF" stroke-width="2.0" marker-end="url(#arrGold)"/>
  <path d="M 902,334 C 922,346 942,360 964,372 C 980,380 992,384 1004,388" fill="none" stroke="#365D8D" stroke-width="3.2" stroke-linecap="round"/>
  <ellipse cx="948" cy="363" rx="11" ry="6" transform="rotate(26 948 363)" fill="none" stroke="#D99B26" stroke-width="1.8"/>
  <text x="1010" y="282" text-anchor="start" class="t-h" font-size="13.2" fill="#B85314">RHA dilated</text>
  <text x="1010" y="299" text-anchor="start" class="t-s" font-size="11.8">(−2.4%, flow preserved)</text>
  <text x="1010" y="376" text-anchor="start" class="t-h" font-size="12.6" fill="#1E4E8C">LHA −19.9% (3D, d = 20%)</text>
  <text x="1010" y="394" text-anchor="start" class="t-h" font-size="12.6" fill="#1E4E8C">−29.6% (0D, d = 30%)</text>
  <text x="1004" y="428" text-anchor="middle" class="t-s" font-size="12">
    Fixed CO, no NE (S = 50% compressed baseline)
  </text>

  <!-- Path B (+ NE Rescue) -->
  <rect x="828" y="478" width="352" height="326" rx="4" fill="#FDF4EC" stroke="#D9A066" stroke-width="1.3"/>
  <rect x="828" y="478" width="352" height="36"  rx="4" fill="#9A3412"/>
  <text x="1004" y="501" text-anchor="middle" font-family="Liberation Serif" font-weight="700" font-size="15" fill="#FFFFFF">
    Path B: + NE Rescue (MAP Recovers)
  </text>
  <text x="1004" y="538" text-anchor="middle" class="t-b" font-size="13.8">
    Monitor MAP rises (60.0 → 68.7 mmHg),
  </text>
  <text x="1004" y="558" text-anchor="middle" class="t-b" font-size="13.8">
    yet hepatic α₁A clamp further cuts LHA flow
  </text>
  <rect x="844" y="574" width="320" height="214" rx="3" fill="#FFFFFF" stroke="#E0B589" stroke-width="1"/>
  <rect x="1054" y="586" width="98" height="44" rx="3" fill="#0F172A" stroke="#334155" stroke-width="1.2"/>
  <polyline points="1062,605 1076,605 1082,594 1088,614 1094,605 1114,605 1120,594 1126,614 1132,605 1144,605"
            fill="none" stroke="#34D399" stroke-width="1.5"/>
  <text x="1103" y="625" text-anchor="middle" font-family="Liberation Serif" font-weight="700" font-size="11.5" fill="#34D399">MAP 68.7 mmHg</text>

  <path d="M 862,664 L 914,664" fill="none" stroke="#365D8D" stroke-width="5.5" stroke-linecap="round"/>
  <path d="M 914,664 C 946,652 978,642 1012,634" fill="none" stroke="#244775" stroke-width="4.4" stroke-linecap="round"/>
  <path d="M 914,664 C 942,680 972,698 1012,714" fill="none" stroke="#244775" stroke-width="2.6" stroke-linecap="round"/>
  <line x1="956" y1="674" x2="948" y2="690" stroke="#B86420" stroke-width="2.4"/>
  <line x1="974" y1="684" x2="966" y2="700" stroke="#B86420" stroke-width="2.4"/>

  <text x="1020" y="654" text-anchor="start" class="t-h" font-size="13.5" fill="#1E3A5F">RHA α₁A clamp</text>
  <text x="1020" y="670" text-anchor="start" class="t-s" font-size="12">(−23.9% vs ref)</text>
  <text x="1020" y="704" text-anchor="start" class="t-h" font-size="13.5" fill="#1E3A5F">LHA −23.1% (r = 1)</text>
  <text x="1020" y="720" text-anchor="start" class="t-s" font-size="11.4">(−20.0% vs r = 1 no-NE;</text>
  <text x="1020" y="734" text-anchor="start" class="t-s" font-size="11.4">−42.5 mL/min vs SYS_iso)</text>
  <text x="1004" y="768" text-anchor="middle" class="t-h" font-size="13.2" fill="#9A3412">
    Exhausted reserve (0D, d = 30%, r = 0): up to −45.7%
  </text>

  <!-- ====================================================================== -->
  <!-- COLUMN 4: CLINICAL OUTCOMES -->
  <!-- ====================================================================== -->
  <rect x="1242" y="86" width="24" height="24" rx="3" fill="#1E3A5F"/>
  <text x="1254" y="103" text-anchor="middle" font-family="Liberation Serif" font-weight="700" font-size="15" fill="#FFFFFF">4</text>
  <text x="1412" y="102" text-anchor="middle" class="t-h" font-size="17.5">Clinical Outcomes</text>
  <text x="1412" y="124" text-anchor="middle" class="t-h" font-size="17.5">(72 h LFT &amp; 7-Day ICU)</text>

  <rect x="1256" y="148" width="290" height="44" rx="4" fill="#FDF2F2" stroke="#C55A5A" stroke-width="1.5"/>
  <text x="1401" y="177" text-anchor="middle" class="t-h" font-size="19" fill="#991B1B">ALT / AST &gt; 80 U/L</text>

  <g stroke="#334155" stroke-width="0.8">
    <circle cx="1334" cy="244" r="5.5" fill="#2E7D6F"/>
    <circle cx="1364" cy="224" r="6.0" fill="#B83A2D"/>
    <circle cx="1396" cy="238" r="5.5" fill="#2E7D6F"/>
    <circle cx="1426" cy="220" r="6.0" fill="#B83A2D"/>
    <circle cx="1456" cy="236" r="5.5" fill="#2E7D6F"/>
    <circle cx="1474" cy="252" r="5.0" fill="#B83A2D"/>
  </g>
  <path d="M 1378,314 Q 1370,282 1356,260" fill="none" stroke="#1E293B" stroke-width="2.0" marker-end="url(#arrSmall)"/>
  <path d="M 1424,314 Q 1432,282 1446,260" fill="none" stroke="#1E293B" stroke-width="2.0" marker-end="url(#arrSmall)"/>

  <!-- 4 Serious Histological Periportal Hepatocytes -->
  <rect x="1264" y="324" width="60" height="88" rx="6" fill="#E8C7BE" stroke="#7A4E48" stroke-width="1.4"/>
  <g stroke="#7A4E48" stroke-width="1.2">
    <line x1="1274" y1="324" x2="1274" y2="314"/>
    <line x1="1284" y1="324" x2="1284" y2="314"/>
    <line x1="1294" y1="324" x2="1294" y2="314"/>
    <line x1="1304" y1="324" x2="1304" y2="314"/>
    <line x1="1314" y1="324" x2="1314" y2="314"/>
  </g>
  <ellipse cx="1294" cy="370" rx="13" ry="15" fill="#8D5863" stroke="#59333C" stroke-width="1.1"/>

  <rect x="1332" y="324" width="64" height="88" rx="6" fill="#DFB2B8" stroke="#7A2E4B" stroke-width="1.5"/>
  <path d="M 1344,324 Q 1352,315 1360,324 M 1368,324 Q 1376,315 1384,324" fill="none" stroke="#7A2E4B" stroke-width="1.4"/>
  <ellipse cx="1364" cy="370" rx="14" ry="15" fill="#6E355C" stroke="#451D3A" stroke-width="1.1"/>
  <circle cx="1352" cy="346" r="3.5" fill="#B83A2D" opacity="0.65"/>
  <circle cx="1378" cy="348" r="3.2" fill="#2E7D6F" opacity="0.65"/>

  <rect x="1404" y="324" width="64" height="88" rx="6" fill="#DFB2B8" stroke="#7A2E4B" stroke-width="1.5"/>
  <path d="M 1416,324 Q 1424,315 1432,324 M 1440,324 Q 1448,315 1456,324" fill="none" stroke="#7A2E4B" stroke-width="1.4"/>
  <ellipse cx="1436" cy="370" rx="14" ry="15" fill="#6E355C" stroke="#451D3A" stroke-width="1.1"/>
  <circle cx="1424" cy="348" r="3.2" fill="#2E7D6F" opacity="0.65"/>
  <circle cx="1448" cy="344" r="3.5" fill="#B83A2D" opacity="0.65"/>

  <rect x="1476" y="324" width="60" height="88" rx="6" fill="#E8C7BE" stroke="#7A4E48" stroke-width="1.4"/>
  <g stroke="#7A4E48" stroke-width="1.2">
    <line x1="1486" y1="324" x2="1486" y2="314"/>
    <line x1="1496" y1="324" x2="1496" y2="314"/>
    <line x1="1506" y1="324" x2="1506" y2="314"/>
    <line x1="1516" y1="324" x2="1516" y2="314"/>
    <line x1="1526" y1="324" x2="1526" y2="314"/>
  </g>
  <ellipse cx="1506" cy="370" rx="13" ry="15" fill="#8D5863" stroke="#59333C" stroke-width="1.1"/>

  <text x="1401" y="436" text-anchor="middle" class="t-b" font-size="13.8">
    Injured periportal hepatocytes (hypothesized)
  </text>

  <!-- Clinical Summary Card -->
  <rect x="1246" y="464" width="310" height="340" rx="4" fill="#FFFFFF" stroke="#B6C6DC" stroke-width="1.3"/>
  <text x="1401" y="490" text-anchor="middle" class="t-h" font-size="15" fill="#1E3A5F">
    Retracted Upper Abd. (<tspan font-style="italic">n</tspan> = 1,506)
  </text>

  <rect x="1258" y="502" width="90" height="52" rx="3" fill="#F4F6F9" stroke="#CBD5E1" stroke-width="1"/>
  <text x="1303" y="520" text-anchor="middle" class="t-s" font-size="11.5">&gt;40 U/L</text>
  <text x="1303" y="544" text-anchor="middle" class="t-h" font-size="16" fill="#1E3A5F">75.5%</text>

  <rect x="1356" y="502" width="90" height="52" rx="3" fill="#FDF2F2" stroke="#D99B9B" stroke-width="1"/>
  <text x="1401" y="520" text-anchor="middle" class="t-s" font-size="11.5" fill="#991B1B">New &gt;80</text>
  <text x="1401" y="544" text-anchor="middle" class="t-h" font-size="16" fill="#991B1B">33.6%</text>

  <rect x="1454" y="502" width="90" height="52" rx="3" fill="#FDF8EC" stroke="#DFC080" stroke-width="1"/>
  <text x="1499" y="520" text-anchor="middle" class="t-s" font-size="11.5" fill="#8C5A12">New &gt;200</text>
  <text x="1499" y="544" text-anchor="middle" class="t-h" font-size="16" fill="#8C5A12">6.4%</text>

  <rect x="1258" y="566" width="286" height="56" rx="3" fill="#FDF2F2" stroke="#C55A5A" stroke-width="1.2"/>
  <text x="1401" y="588" text-anchor="middle" class="t-h" font-size="13.5" fill="#991B1B">
    7-Day Postop ICU Admission (&gt;80 vs ≤80)
  </text>
  <text x="1401" y="611" text-anchor="middle" class="t-h" font-size="14" fill="#141923">
    74.9% vs 62.1% (aOR 1.82, <tspan font-style="italic">P</tspan> = 0.0003)
  </text>

  <rect x="1258" y="634" width="286" height="62" rx="3" fill="#EEF4FA" stroke="#8FB2D4" stroke-width="1.1"/>
  <text x="1401" y="655" text-anchor="middle" class="t-b" font-size="13" fill="#1E3A5F">
    No NE (<tspan font-style="italic">n</tspan> = 782): ≤0.362 → &gt;0.362 rate
  </text>
  <text x="1401" y="681" text-anchor="middle" class="t-h" font-size="15.5" fill="#1E4E8C">
    26.6% → 33.4% (+6.8 pp)
  </text>

  <rect x="1258" y="706" width="286" height="62" rx="3" fill="#FDF5EC" stroke="#D9A066" stroke-width="1.1"/>
  <text x="1401" y="727" text-anchor="middle" class="t-b" font-size="13" fill="#8C3B10">
    With NE (<tspan font-style="italic">n</tspan> = 717): ≤0.362 → &gt;0.362 rate
  </text>
  <text x="1401" y="753" text-anchor="middle" class="t-h" font-size="15.5" fill="#9A3412">
    36.2% → 38.3% (+2.1 pp)
  </text>

  <text x="1401" y="791" text-anchor="middle" class="t-s" font-size="11.8">
    Crude LBW strata (<tspan font-style="italic">n</tspan> = 1,499); interaction <tspan font-style="italic">P</tspan> = 0.237
  </text>

  <!-- Bottom Mitigations Bar -->
  <rect x="26" y="840" width="1548" height="44" rx="4" fill="#EDF7F2" stroke="#5AA483" stroke-width="1.3"/>
  <text x="800" y="868" text-anchor="middle" class="t-h" font-size="15" fill="#17523A">
    Testable Quality-Control Mitigations:  (1) LBW-guided remifentanil + multimodal analgesia   |   (2) Lower CO₂ pneumoperitoneum   |   (3) Cushioned retractor with scheduled release
  </text>
</svg>
"""


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(SVG_PATH, "w", encoding="utf-8") as f:
        f.write(SVG_CONTENT)

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
@page {{ size: 1600px 900px; margin: 0; }}
html, body {{ margin: 0; padding: 0; width: 1600px; height: 900px; overflow: hidden; background: #fff; }}
svg {{ display: block; width: 1600px; height: 900px; }}
</style></head><body>{SVG_CONTENT}</body></html>"""
    with open(HTML_TMP, "w", encoding="utf-8") as f:
        f.write(html)

    subprocess.run([
        "chromium", "--headless", "--disable-gpu", "--no-sandbox",
        f"--print-to-pdf={PDF_PATH}", "--no-pdf-header-footer",
        f"file://{HTML_TMP}"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    subprocess.run([
        "gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=png16m", "-r240",
        f"-sOutputFile={PNG_PATH}", PDF_PATH
    ], check=True)
    im = Image.open(PNG_PATH).convert("RGB")
    im.save(PNG_PATH, format="PNG", dpi=(600, 600))

    subprocess.run([
        "gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=eps2write",
        f"-sOutputFile={EPS_PATH}", PDF_PATH
    ], check=True)
    print(f"Built serious pure-Python vector Fig. 5: {PNG_PATH} ({im.size[0]}x{im.size[1]})")


if __name__ == "__main__":
    main()
