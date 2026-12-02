# frozen_string_literal: true

require 'cgi'
require 'fileutils'
require 'json'

module CodeJie
  module SearchIndexGenerator
    HEADING_REGEX = /<h([23])\b[^>]*\bid="([^"]+)"[^>]*>(.*?)<\/h\1>/m
    TAG_REGEX = /<[^>]+>/

    def self.clean_text(html)
      text = html.to_s.gsub(TAG_REGEX, ' ')
      text = CGI.unescapeHTML(text)
      text.gsub(/\s+/, ' ').strip
    end

    def self.with_baseurl(baseurl, path)
      return path if path.nil? || path.empty?
      return path if baseurl.nil? || baseurl.empty?

      "#{baseurl.chomp('/')}/#{path.sub(%r{\A/}, '')}"
    end

    def self.build_payload(site)
      baseurl = site.config['baseurl'].to_s
      content_types = site.data['content_types'] || {}

      posts = site.posts.docs
        .reject { |doc| doc.data['hidden'] == true }
        .sort_by { |doc| doc.date }
        .reverse
        .map do |doc|
          rendered = doc.content.to_s
          sections = []
          rendered.scan(HEADING_REGEX) do |level, id, inner|
            label = clean_text(inner)
            next if label.empty?

            sections << {
              'id' => id,
              'text' => label,
              'level' => level.to_i
            }
          end

          raw_desc = doc.data['description']
          desc = if raw_desc && !raw_desc.to_s.strip.empty?
                   clean_text(raw_desc)
                 else
                   clean_text(doc.data['excerpt'].to_s)[0, 180]
                 end

          kind_key = doc.data['content_type'].to_s
          kind_label = content_types.dig(kind_key, 'label') || kind_key

          {
            'title' => doc.data['title'].to_s,
            'url' => with_baseurl(baseurl, doc.url),
            'date' => doc.date.strftime('%Y-%m-%d'),
            'domain' => Array(doc.data['categories']).first.to_s,
            'type' => kind_label,
            'tags' => Array(doc.data['tags']).map(&:to_s),
            'description' => desc,
            'sections' => sections
          }
        end

      routes = Array(site.data.dig('roadmap', 'routes')).map do |route|
        papers = Array(route['papers']).map { |p| "#{p['title']} #{p['topic']}" }
        {
          'title' => route['label'].to_s,
          'url' => with_baseurl(baseurl, "/roadmap/##{route['id']}"),
          'subtitle' => route['question'].to_s,
          'keywords' => papers.join(' ')
        }
      end

      projects = Array(site.data['projects']).map do |project|
        demos = Array(project['demos']).map { |d| d['label'].to_s }
        {
          'title' => project['title'].to_s,
          'url' => with_baseurl(baseurl, project.dig('demos', 0, 'url') || '/projects/'),
          'category' => project['category'].to_s,
          'subtitle' => project['description'].to_s,
          'keywords' => demos.join(' ')
        }
      end

      {
        'posts' => posts,
        'routes' => routes,
        'projects' => projects
      }
    end
  end
end

Jekyll::Hooks.register :site, :post_write do |site|
  output_path = File.join(site.dest, 'assets', 'js', 'data', 'search-index.json')
  FileUtils.mkdir_p(File.dirname(output_path))
  payload = CodeJie::SearchIndexGenerator.build_payload(site)
  File.write(output_path, JSON.generate(payload), encoding: 'UTF-8')
end
