# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **Computer Vision project for Wolffia cultivation monitoring**. Wolffia (also known as watermeal) is the world's smallest flowering aquatic plant, cultivated here in a controlled indoor hydroponic setup.

The goal is to develop computer vision capabilities to analyze Wolffia growth — including coverage estimation, density measurement, and growth rate tracking from top-down tank images.

## Dataset

The current dataset (`LINE_ALBUM_4669_260604_*.jpg`) consists of 7 JPEG images captured on 2026-06-04 showing the cultivation tank from various angles and at different states of Wolffia density.

**What the images show:**
- A rectangular black plastic tray filled with water and dense green Wolffia biomass
- Blue PVC pipe water circulation system (with inlet/outlet pump)
- LED grow lighting mounted above the tank
- A dark tent enclosure controlling the growing environment
- Some images show disturbed Wolffia surface (streaks/trails from water flow or harvesting activity)

The images represent a range of coverage states — from near-complete green surface coverage to partially disturbed distributions — useful for training and testing coverage estimation models.

## Intended Computer Vision Tasks

- **Coverage estimation**: Calculate the percentage of tank surface covered by Wolffia
- **Density analysis**: Distinguish dense vs. sparse growth regions
- **Growth tracking**: Compare images over time to measure biomass increase
- **Contamination detection**: Identify dark patches (non-Wolffia material) within the green mass

## Key Visual Characteristics

- Wolffia appears as fine-grained bright to medium green texture
- Water gaps appear dark (near-black) where Wolffia is absent
- Contamination/debris appears as irregular dark patches within the green
- Reflections and foam from the pump outlet can appear as white/light patches — these are not Wolffia
