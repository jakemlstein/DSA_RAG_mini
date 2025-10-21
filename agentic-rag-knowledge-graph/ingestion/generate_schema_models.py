"""
Example script showing how to use the Schema.org model generator

This demonstrates both CLI and programmatic usage.
"""

from schema_org_generator import generate_models_from_urls


# Example 1: Generate models for legal/legislation entities
def generate_legal_models():
    """Generate models for legal domain entities"""
    urls = [
        "https://schema.org/Legislation",
        "https://schema.org/LegislativeBuilding",
        "https://schema.org/GovernmentOrganization",
    ]

    code = generate_models_from_urls(urls=urls, output_file="legal_models.py")

    print("\n" + "=" * 60)
    print("Legal Models Preview:")
    print("=" * 60)
    print(code[:500] + "...\n")


# Example 2: Generate models for educational entities
def generate_education_models():
    """Generate models for education domain entities"""
    urls = [
        "https://schema.org/CollegeOrUniversity",
        "https://schema.org/Organization",
        "https://schema.org/Person",
    ]

    code = generate_models_from_urls(urls=urls, output_file="education_models.py")

    print("\n" + "=" * 60)
    print("Education Models Preview:")
    print("=" * 60)
    print(code[:500] + "...\n")


# Example 3: Custom domain entities
def generate_custom_models():
    """Generate models for your specific domain"""
    urls = [
        "https://schema.org/Article",
        "https://schema.org/Chapter",
        "https://schema.org/Legislation",
        "https://schema.org/Organization",
    ]

    code = generate_models_from_urls(
        urls=urls, output_file="custom_generated_models.py"
    )

    return code


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == "legal":
            generate_legal_models()
        elif sys.argv[1] == "education":
            generate_education_models()
        elif sys.argv[1] == "custom":
            generate_custom_models()
        else:
            print("Usage: python generate_schema_models.py [legal|education|custom]")
    else:
        # Default: Generate custom models
        print("Generating custom domain models...")
        generate_custom_models()
        print("\n✓ Done! Check custom_generated_models.py")

